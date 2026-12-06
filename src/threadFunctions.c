#define _POSIX_C_SOURCE 200809L
#include "graph.h"
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <float.h>
#include "dataset.h"

#include "timeFunctions.h"

static int observer_should_cancel(GraphObserver *observer) {
    return observer && observer->should_cancel &&
           observer->should_cancel(observer->context);
}

typedef struct {
    int filter_idx;
    int count;
} FilterOrderItem;

static int compare_filter_order_desc(const void *left, const void *right) {
    const FilterOrderItem *a = (const FilterOrderItem *)left;
    const FilterOrderItem *b = (const FilterOrderItem *)right;
    if (a->count > b->count) return -1;
    if (a->count < b->count) return 1;
    return (a->filter_idx > b->filter_idx) - (a->filter_idx < b->filter_idx);
}

static DatasetInfo build_filter_dataset(const DatasetInfo *dataset, int filter_idx) {
    DatasetInfo filter_dataset;
    filter_dataset.num_vectors = dataset->filterInfo.filtersPoints[filter_idx].count;
    filter_dataset.num_dimensions = dataset->num_dimensions > 0 ? dataset->num_dimensions : 100;
    filter_dataset.filterInfo.filtersPoints = NULL;
    filter_dataset.filterInfo.num_filters = 0;
    filter_dataset.datapoints = filter_dataset.num_vectors > 0
        ? (DataPoint *)calloc((size_t)filter_dataset.num_vectors, sizeof(DataPoint))
        : NULL;
    if (filter_dataset.num_vectors > 0 && !filter_dataset.datapoints) {
        fprintf(stderr, "Memory allocation failed for filter_dataset.datapoints!\n");
        exit(1);
    }
    for (int j = 0; j < filter_dataset.num_vectors; j++) {
        int point_idx = dataset->filterInfo.filtersPoints[filter_idx].point_indexes[j];
        if (point_idx < 0 || point_idx >= dataset->num_vectors) {
            fprintf(stderr, "Invalid point index %d in filter %d\n", point_idx, filter_idx);
            continue;
        }
        filter_dataset.datapoints[j].category = dataset->datapoints[point_idx].category;
        filter_dataset.datapoints[j].point_index = dataset->datapoints[point_idx].point_index;
        filter_dataset.datapoints[j].timestamp = dataset->datapoints[point_idx].timestamp;
        filter_dataset.datapoints[j].vectors = &dataset->datapoints[point_idx].vectors[0];
    }
    return filter_dataset;
}

typedef struct {
    int tid;
    double work_time;
    double total_wall_time;
    int points_indexed;
    int categories_touched;
    struct HybridSharedState *shared;
} HybridWorkerArgs;

typedef struct HybridSharedState {
    const DatasetInfo *dataset;
    const FilterOrderItem *sorted;
    int num_filters;
    int large_count;
    int num_threads;
    int L_small;
    int R_small;
    float a;
    uint64_t base_seed;
    Graph *filter_graph;
    pthread_barrier_t barrier;

    /* Phase 1 state: written by tid 0 before barrier 1, freed by tid 0 after barrier 2. */
    DatasetInfo cur_filter_ds;
    Graph cur_graph;
    int cur_medoid;
    int *cur_perm;
    VertexLocks *cur_locks;
    int cur_total_points;
    int next_point;

    /* Phase 2 dynamic work-stealing index across small categories. */
    int next_small;
} HybridSharedState;

static void *hybrid_stitched_worker(void *arg) {
    HybridWorkerArgs *w = (HybridWorkerArgs *)arg;
    HybridSharedState *shared = w->shared;
    int tid = w->tid;
    double worker_start = get_current_time();

    /* Phase 1: cooperative intra-category indexing for large categories. */
    for (int k = 0; k < shared->large_count; k++) {
        int fidx = shared->sorted[k].filter_idx;
        if (tid == 0) {
            double prep_start = get_current_time();
            shared->cur_filter_ds = build_filter_dataset(shared->dataset, fidx);
            uint64_t cat_seed = shared->base_seed ^
                ((uint64_t)(fidx + 1) * UINT64_C(0x9e3779b97f4a7c15));
            shared->cur_medoid = 0;
            shared->cur_perm = NULL;
            shared->cur_graph = vamana_prepare_graph_seeded(
                shared->cur_filter_ds, shared->R_small, cat_seed,
                &shared->cur_medoid, &shared->cur_perm);
            shared->cur_total_points = shared->cur_perm ? shared->cur_graph.num_points : 0;
            shared->cur_locks = shared->cur_total_points > 0
                ? vertex_locks_create(shared->cur_total_points) : NULL;
            __atomic_store_n(&shared->next_point, 0, __ATOMIC_RELAXED);
            w->work_time += get_elapsed_time(prep_start);
        }
        pthread_barrier_wait(&shared->barrier);

        int total_pts = shared->cur_total_points;
        if (total_pts > 0) {
            double t0 = get_current_time();
            int T = shared->num_threads;
            for (;;) {
                int cur = __atomic_load_n(&shared->next_point, __ATOMIC_RELAXED);
                int batch;
                do {
                    if (cur >= total_pts) goto phase1_category_done;
                    int rem = total_pts - cur;
                    batch = rem / (4 * T);
                    if (batch < 1) batch = 1;
                    if (batch > 16) batch = 16;
                } while (!__atomic_compare_exchange_n(
                    &shared->next_point, &cur, cur + batch, 1,
                    __ATOMIC_RELAXED, __ATOMIC_RELAXED));
                int end = cur + batch;
                if (end > total_pts) end = total_pts;
                for (int idx = cur; idx < end; idx++) {
                    vamana_index_point_locked(&shared->cur_graph,
                                              shared->cur_perm[idx],
                                              shared->cur_medoid,
                                              shared->L_small, shared->a,
                                              shared->R_small,
                                              shared->cur_locks);
                    w->points_indexed++;
                }
            }
phase1_category_done:
            w->work_time += get_elapsed_time(t0);
            w->categories_touched++;
        }

        pthread_barrier_wait(&shared->barrier);
        if (tid == 0) {
            vertex_locks_destroy(shared->cur_locks);
            shared->cur_locks = NULL;
            free(shared->cur_perm);
            shared->cur_perm = NULL;
            free(shared->cur_filter_ds.datapoints);
            shared->cur_filter_ds.datapoints = NULL;
            shared->filter_graph[fidx] = shared->cur_graph;
        }
    }

    /* Phase 2: dynamic LPT work-stealing across small categories. */
    for (;;) {
        int k = __atomic_fetch_add(&shared->next_small, 1, __ATOMIC_RELAXED);
        if (k >= shared->num_filters) break;
        int fidx = shared->sorted[k].filter_idx;
        double t0 = get_current_time();
        DatasetInfo fds = build_filter_dataset(shared->dataset, fidx);
        uint64_t cat_seed = shared->base_seed ^
            ((uint64_t)(fidx + 1) * UINT64_C(0x9e3779b97f4a7c15));
        shared->filter_graph[fidx] = vamana_indexing_fast(
            fds, shared->L_small, shared->a, shared->R_small, cat_seed);
        free(fds.datapoints);
        w->work_time += get_elapsed_time(t0);
        w->points_indexed += shared->sorted[k].count;
        w->categories_touched++;
    }

    w->total_wall_time = get_elapsed_time(worker_start);
    return NULL;
}

// Function to compare two integers for sorting
int compare_desc(const void* a, const void* b) {
    return (*(int*)b - *(int*)a);
}

// Function to execute by each thread (used by observed visualizer path)
void* thread_function_vamana_indexing(void* args) {

    ThreadArgs* thread_args = (ThreadArgs*) args;
    DatasetInfo* dataset = thread_args->dataset;
    int* filterList = thread_args->filterList;
    int numOfFilters = thread_args->numOfFilters;
    int L_small = thread_args->L_small;
    float a = thread_args->a;
    int R_small = thread_args->R_small;

    double start_time = get_current_time();
    double total_time = 0.0;
    double max_time = 0.0;
    double min_time = DBL_MAX;
    double avg_time = 0.0;

    printf("Thread %d | numofFilters %d:\n", thread_args->id, numOfFilters);

    // Process the assigned filters
    for (int i = 0; i < numOfFilters; i++) {
        if (observer_should_cancel(thread_args->observer)) break;
        int filterIndex = filterList[i];

        if (filterIndex < 0 || filterIndex >= dataset->filterInfo.num_filters) {
            printf("Thread %d: Invalid filterIndex %d\n", thread_args->id, filterIndex);
            continue;
        }

        double start_filter_time = get_current_time();
        DatasetInfo filter_dataset = build_filter_dataset(dataset, filterIndex);

        Graph temp_graph = vamana_indexing_observed(filter_dataset, L_small, a, R_small,
                                                   thread_args->observer);
        thread_args->filter_graph[i] = temp_graph;
        free(filter_dataset.datapoints);

        double end_filter_time = get_current_time();
        double filter_time = end_filter_time - start_filter_time;
        total_time += filter_time;
        if(filter_time > max_time){
            max_time = filter_time;
        }
        if(filter_time < min_time){
            min_time = filter_time;
        }
    }
    double elapsedTime = get_elapsed_time(start_time);
    avg_time = numOfFilters > 0 ? total_time / numOfFilters : 0.0;
    thread_args->totalTimeTaken = elapsedTime;
    thread_args->min_time = numOfFilters > 0 ? min_time : 0.0;
    thread_args->max_time = max_time;
    thread_args->avg_time = avg_time;
    return NULL;
}

static Graph* run_observed_stitched_indexing(DatasetInfo* dataset, int L_small, float a,
                                             int R_small, int numOfThreads, FILE* resultFile,
                                             GraphObserver *observer) {
    int num_filters = dataset->filterInfo.num_filters;
    pthread_t* threads = (pthread_t*) malloc((size_t)numOfThreads * sizeof(pthread_t));
    ThreadArgs* thread_args = (ThreadArgs*) malloc((size_t)numOfThreads * sizeof(ThreadArgs));
    int* threadLoad = (int*) calloc((size_t)numOfThreads, sizeof(int));
    int* threadFilterCount = (int*) calloc((size_t)numOfThreads, sizeof(int));
    int* threadFilterList = (int*) malloc((size_t)numOfThreads * (size_t)num_filters * sizeof(int));

    if (!threads || !thread_args || !threadLoad || !threadFilterCount || !threadFilterList) {
        fprintf(stderr, "Memory allocation failed in observed stitched indexing.\n");
        exit(1);
    }
    for (int i = 0; i < numOfThreads * num_filters; i++) threadFilterList[i] = -1;

    if (numOfThreads == 1) {
        threadFilterCount[0] = num_filters;
        for (int i = 0; i < num_filters; i++) {
            threadFilterList[i] = i;
        }
    } else {
        for (int i = 0; i < num_filters; i++) {
            int min_thread = 0;
            for (int j = 0; j < numOfThreads; j++) {
                if (threadLoad[j] < threadLoad[min_thread]) {
                    min_thread = j;
                }
            }
            threadFilterList[min_thread * num_filters + threadFilterCount[min_thread]] = i;
            ++threadFilterCount[min_thread];
            int count = dataset->filterInfo.filtersPoints[i].count;
            if (count > (int)(count * 0.005)) {
                threadLoad[min_thread] += (int)ceil(2.5 * count);
            } else {
                threadLoad[min_thread] += count;
            }
        }
    }

    for (int i = 0; i < numOfThreads; i++) {
        thread_args[i].id = i;
        thread_args[i].dataset = dataset;
        thread_args[i].filterList = threadFilterCount[i] > 0
            ? (int*)malloc((size_t)threadFilterCount[i] * sizeof(int)) : NULL;
        for (int j = 0; j < threadFilterCount[i]; j++) {
            thread_args[i].filterList[j] = threadFilterList[i * num_filters + j];
        }
        thread_args[i].numOfFilters = threadFilterCount[i];
        thread_args[i].L_small = L_small;
        thread_args[i].a = a;
        thread_args[i].R_small = R_small;
        thread_args[i].observer = observer;
        thread_args[i].filter_graph = threadFilterCount[i] > 0
            ? (Graph*)calloc((size_t)threadFilterCount[i], sizeof(Graph)) : NULL;
        thread_args[i].totalTimeTaken = 0.0;
        thread_args[i].avg_time = 0.0;
        thread_args[i].min_time = 0.0;
        thread_args[i].max_time = 0.0;
        pthread_create(&threads[i], NULL, thread_function_vamana_indexing, &thread_args[i]);
    }

    Graph* filter_graph = (Graph*) calloc((size_t)num_filters, sizeof(Graph));
    for (int i = 0; i < numOfThreads; i++) {
        pthread_join(threads[i], NULL);
        if (resultFile) {
            fprintf(resultFile,
                    "Thread %d / %d -> #Filters = %d | min_time=%.2f | max_time=%.2f | avg_time=%.2f | total_time_taken=%.2f |\n",
                    i + 1, numOfThreads, threadFilterCount[i],
                    thread_args[i].min_time, thread_args[i].max_time,
                    thread_args[i].avg_time, thread_args[i].totalTimeTaken);
        }
        for (int j = 0; j < threadFilterCount[i]; j++) {
            int fidx = threadFilterList[i * num_filters + j];
            filter_graph[fidx] = thread_args[i].filter_graph[j];
        }
        free(thread_args[i].filter_graph);
        free(thread_args[i].filterList);
    }

    free(threadFilterList);
    free(threadFilterCount);
    free(threadLoad);
    free(threads);
    free(thread_args);
    return filter_graph;
}

Graph* threadStitchedVamanaIndexing_observed(DatasetInfo* dataset, int L_small, float a,
                                             int R_small, int numOfThreads, FILE* resultFile,
                                             GraphObserver *observer) {
    if (dataset == NULL) {
        printf("Dataset is NULL\n");
        return NULL;
    }
    if (dataset->filterInfo.filtersPoints == NULL || dataset->filterInfo.num_filters == 0) {
        printf("No filters present\n");
        return NULL;
    }
    if (numOfThreads < 1) numOfThreads = 1;

    if (observer != NULL) {
        return run_observed_stitched_indexing(dataset, L_small, a, R_small,
                                              numOfThreads, resultFile, observer);
    }

    int num_filters = dataset->filterInfo.num_filters;
    Graph* filter_graph = (Graph*) calloc((size_t)num_filters, sizeof(Graph));
    FilterOrderItem* sorted = (FilterOrderItem*) malloc((size_t)num_filters * sizeof(FilterOrderItem));
    if (!filter_graph || !sorted) {
        fprintf(stderr, "Memory allocation failed in stitched indexing.\n");
        exit(1);
    }
    for (int i = 0; i < num_filters; i++) {
        sorted[i].filter_idx = i;
        sorted[i].count = dataset->filterInfo.filtersPoints[i].count;
    }
    qsort(sorted, (size_t)num_filters, sizeof(FilterOrderItem), compare_filter_order_desc);

    uint64_t base_seed = (((uint64_t)(unsigned int)rand()) << 32) ^
                         (uint64_t)(unsigned int)rand() ^
                         UINT64_C(0x517cc1b727220a95);

    if (numOfThreads == 1) {
        double start_time = get_current_time();
        double min_time = DBL_MAX;
        double max_time = 0.0;
        double sum_time = 0.0;
        for (int k = 0; k < num_filters; k++) {
            int fidx = sorted[k].filter_idx;
            double t0 = get_current_time();
            DatasetInfo fds = build_filter_dataset(dataset, fidx);
            uint64_t cat_seed = base_seed ^
                ((uint64_t)(fidx + 1) * UINT64_C(0x9e3779b97f4a7c15));
            filter_graph[fidx] = vamana_indexing_fast(fds, L_small, a, R_small, cat_seed);
            free(fds.datapoints);
            double dt = get_elapsed_time(t0);
            sum_time += dt;
            if (dt < min_time) min_time = dt;
            if (dt > max_time) max_time = dt;
        }
        double elapsed = get_elapsed_time(start_time);
        if (resultFile) {
            fprintf(resultFile,
                    "Thread 1 / 1 -> #Filters = %d | min_time=%.2f | max_time=%.2f | avg_time=%.2f | total_time_taken=%.2f |\n",
                    num_filters, num_filters > 0 ? min_time : 0.0, max_time,
                    num_filters > 0 ? sum_time / num_filters : 0.0, elapsed);
        }
        free(sorted);
        return filter_graph;
    }

    int large_threshold = 4 * R_small > 128 ? 4 * R_small : 128;
    int large_count = 0;
    while (large_count < num_filters &&
           R_small > 0 &&
           sorted[large_count].count >= large_threshold &&
           sorted[large_count].count >= R_small) {
        large_count++;
    }

    HybridSharedState shared;
    memset(&shared, 0, sizeof(shared));
    shared.dataset = dataset;
    shared.sorted = sorted;
    shared.num_filters = num_filters;
    shared.large_count = large_count;
    shared.num_threads = numOfThreads;
    shared.L_small = L_small;
    shared.a = a;
    shared.R_small = R_small;
    shared.base_seed = base_seed;
    shared.filter_graph = filter_graph;
    shared.next_small = large_count;
    pthread_barrier_init(&shared.barrier, NULL, (unsigned int)numOfThreads);

    pthread_t* threads = (pthread_t*) malloc((size_t)numOfThreads * sizeof(pthread_t));
    HybridWorkerArgs* workers = (HybridWorkerArgs*) calloc((size_t)numOfThreads, sizeof(HybridWorkerArgs));
    if (!threads || !workers) {
        fprintf(stderr, "Memory allocation failed allocating worker threads.\n");
        exit(1);
    }

    for (int i = 0; i < numOfThreads; i++) {
        workers[i].tid = i;
        workers[i].shared = &shared;
        pthread_create(&threads[i], NULL, hybrid_stitched_worker, &workers[i]);
    }
    for (int i = 0; i < numOfThreads; i++) {
        pthread_join(threads[i], NULL);
        if (resultFile) {
            fprintf(resultFile,
                    "Thread %d / %d -> #Categories = %d | #Points = %d | active_time=%.2f | total_time_taken=%.2f |\n",
                    i + 1, numOfThreads, workers[i].categories_touched,
                    workers[i].points_indexed, workers[i].work_time,
                    workers[i].total_wall_time);
        }
    }

    pthread_barrier_destroy(&shared.barrier);
    free(workers);
    free(threads);
    free(sorted);
    return filter_graph;
}

Graph* threadStitchedVamanaIndexing(DatasetInfo* dataset, int L_small, float a, int R_small,
                                    int numOfThreads, FILE* resultFile) {
    return threadStitchedVamanaIndexing_observed(dataset, L_small, a, R_small,
                                                 numOfThreads, resultFile, NULL);
}
