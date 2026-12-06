#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>  // for AVX intrinsics
#include <pthread.h>

#include "../headers/graph.h"
#include "../headers/dataset.h"
#include "../headers/structs.h"

typedef struct {
    GraphObserver *observer;
    int filter_category;
    int current_point;
    int completed_points;
    int total_points;
} VamanaTrace;

typedef struct {
    float distance;
    int original_position;
    int point_index;
} RankedPoint;

static int compare_ranked_points(const void *left, const void *right) {
    const RankedPoint *a = (const RankedPoint *)left;
    const RankedPoint *b = (const RankedPoint *)right;
    int a_nan = isnan(a->distance);
    int b_nan = isnan(b->distance);
    if (a_nan != b_nan) return a_nan ? 1 : -1;
    if (a->distance < b->distance) return -1;
    if (a->distance > b->distance) return 1;
    return (a->original_position > b->original_position) -
           (a->original_position < b->original_position);
}

static int reserve_int_array(int **array, int *capacity, int required, int maximum) {
    if (required <= *capacity) return 1;
    int new_capacity = *capacity > 0 ? *capacity : 1;
    while (new_capacity < required) {
        if (new_capacity > maximum / 2) {
            new_capacity = maximum;
            break;
        }
        new_capacity *= 2;
    }
    if (new_capacity < required) return 0;
    int *grown = (int *)realloc(*array, (size_t)new_capacity * sizeof(**array));
    if (!grown) return 0;
    *array = grown;
    *capacity = new_capacity;
    return 1;
}

typedef struct {
    int point_index;
    unsigned char flags;
    unsigned char occupied;
} GreedyMembershipSlot;

static size_t greedy_membership_hash(int point_index) {
    uint32_t value = (uint32_t)point_index;
    value ^= value >> 16;
    value *= UINT32_C(0x7feb352d);
    value ^= value >> 15;
    value *= UINT32_C(0x846ca68b);
    value ^= value >> 16;
    return (size_t)value;
}

static GreedyMembershipSlot *find_greedy_membership_slot(
    GreedyMembershipSlot *slots, size_t capacity, int point_index) {
    size_t at = greedy_membership_hash(point_index) & (capacity - 1);
    while (slots[at].occupied && slots[at].point_index != point_index)
        at = (at + 1) & (capacity - 1);
    return &slots[at];
}

static int grow_greedy_membership(GreedyMembershipSlot **slots, size_t *capacity) {
    if (*capacity > SIZE_MAX / 2 / sizeof(**slots)) return 0;
    size_t new_capacity = *capacity * 2;
    GreedyMembershipSlot *grown = (GreedyMembershipSlot *)calloc(
        new_capacity, sizeof(*grown));
    if (!grown) return 0;
    for (size_t i = 0; i < *capacity; i++) {
        if (!(*slots)[i].occupied) continue;
        GreedyMembershipSlot *slot = find_greedy_membership_slot(
            grown, new_capacity, (*slots)[i].point_index);
        *slot = (*slots)[i];
    }
    free(*slots);
    *slots = grown;
    *capacity = new_capacity;
    return 1;
}

static GreedyMembershipSlot *get_greedy_membership_slot(
    GreedyMembershipSlot **slots, size_t *capacity, size_t *used, int point_index) {
    GreedyMembershipSlot *slot = find_greedy_membership_slot(
        *slots, *capacity, point_index);
    if (slot->occupied) return slot;
    if (*used >= *capacity - *capacity / 3) {
        if (!grow_greedy_membership(slots, capacity)) return NULL;
        slot = find_greedy_membership_slot(*slots, *capacity, point_index);
    }
    slot->point_index = point_index;
    slot->flags = 0;
    slot->occupied = 1;
    (*used)++;
    return slot;
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

struct VertexLocks {
    pthread_mutex_t *mutexes;
    int mask;
    int count;
};

VertexLocks *vertex_locks_create(int num_points) {
    int target = num_points > 0 ? num_points : 1;
    if (target > 4096) target = 4096;
    int size = 1;
    while (size < target) size <<= 1;

    VertexLocks *locks = (VertexLocks *)malloc(sizeof(*locks));
    if (!locks) return NULL;
    locks->mutexes = (pthread_mutex_t *)malloc((size_t)size * sizeof(*locks->mutexes));
    if (!locks->mutexes) {
        free(locks);
        return NULL;
    }
    locks->count = size;
    locks->mask = size - 1;
    for (int i = 0; i < size; i++) {
        pthread_mutex_init(&locks->mutexes[i], NULL);
    }
    return locks;
}

void vertex_locks_destroy(VertexLocks *locks) {
    if (!locks) return;
    for (int i = 0; i < locks->count; i++) {
        pthread_mutex_destroy(&locks->mutexes[i]);
    }
    free(locks->mutexes);
    free(locks);
}

static inline void lock_vertex(VertexLocks *locks, int u) {
    if (locks) pthread_mutex_lock(&locks->mutexes[u & locks->mask]);
}

static inline void unlock_vertex(VertexLocks *locks, int u) {
    if (locks) pthread_mutex_unlock(&locks->mutexes[u & locks->mask]);
}

static int trace_point_id(const Graph *graph, int local_index) {
    if (!graph || local_index < 0 || local_index >= graph->num_points) return -1;
    return graph->points[local_index].index;
}

static void emit_vamana_event_with_candidates(VamanaTrace *trace, const Graph *graph,
                                              VamanaEventType type, int source_local,
                                              int target_local, int candidate_count,
                                              int selected_count,
                                              const int *candidate_positions,
                                              int candidate_position_count) {
    if (!trace || !trace->observer || !trace->observer->on_event) return;
    VamanaEvent event;
    event.type = type;
    event.filter_category = trace->filter_category;
    event.completed_points = trace->completed_points;
    event.total_points = trace->total_points;
    event.source_index = trace_point_id(graph, source_local);
    event.target_index = trace_point_id(graph, target_local);
    event.witness_index = -1;
    event.source_position = source_local;
    event.target_position = target_local;
    event.candidate_count = candidate_count;
    event.selected_count = selected_count;
    event.candidate_positions = candidate_positions;
    event.candidate_position_count = candidate_position_count;
    trace->observer->on_event(trace->observer->context, graph, &event);
}

static void emit_vamana_event(VamanaTrace *trace, const Graph *graph,
                              VamanaEventType type, int source_local, int target_local,
                              int candidate_count, int selected_count) {
    emit_vamana_event_with_candidates(trace, graph, type, source_local, target_local,
                                      candidate_count, selected_count, NULL, 0);
}

static int trace_should_cancel(const VamanaTrace *trace) {
    return trace && trace->observer && trace->observer->should_cancel &&
           trace->observer->should_cancel(trace->observer->context);
}

static void emit_pruned_candidate(VamanaTrace *trace, const Graph *graph,
                                  int point_local, int candidate_local, int witness_local,
                                  int candidate_count, int selected_count) {
    if (!trace || !trace->observer || !trace->observer->on_event) return;
    VamanaEvent event;
    event.type = VAMANA_EVENT_CANDIDATE_PRUNED;
    event.filter_category = trace->filter_category;
    event.completed_points = trace->completed_points;
    event.total_points = trace->total_points;
    event.source_index = trace_point_id(graph, point_local);
    event.target_index = trace_point_id(graph, candidate_local);
    event.witness_index = trace_point_id(graph, witness_local);
    event.source_position = point_local;
    event.target_position = candidate_local;
    event.candidate_count = candidate_count;
    event.selected_count = selected_count;
    event.candidate_positions = NULL;
    event.candidate_position_count = 0;
    trace->observer->on_event(trace->observer->context, graph, &event);
}



/**
 * Initializes a graph with the given dataset and maximum number of edges
 *
 * @param dataset The dataset to use for initializing the graph
 * @param max_edges The maximum number of edges that each point in the graph can have
 * @return A pointer to the newly created graph
 */
Graph initialise_graph(DatasetInfo* dataset, int max_edges) {
    Graph graph;

    int base_num_points = dataset->num_vectors;
    int base_num_dimensions = dataset->num_dimensions > 0 ? dataset->num_dimensions : 100;

    graph.points = (Point*)malloc(base_num_points * sizeof(Point));

    if (!graph.points) {
        printf("Memory allocation failed!\n");
        exit(1);
    }

    graph.num_points = base_num_points;
    graph.num_dimensions = base_num_dimensions;

    // Initialize points with dataset values
    for (int i = 0; i < base_num_points; i++) {
        graph.points[i].index = i;
        graph.points[i].category = dataset->datapoints[i].category;

        // Allocate memory for coordinates
        graph.points[i].coordinates = (float*)malloc(base_num_dimensions * sizeof(float));
        if (!graph.points[i].coordinates) {
            printf("Memory allocation failed!\n");
            exit(1);
        }

        // Initialize coordinates
        for (int j = 0; j < base_num_dimensions; j++) {
            graph.points[i].coordinates[j] = dataset->datapoints[i].vectors[j];
        }

        // Initialize edges with no connections
        graph.points[i].edges = malloc(max_edges * sizeof(int));
        graph.points[i].edge_count = 0;
    }
    return graph;
}

// Free the memory allocated for the graph
void free_graph(Graph graph) {
    for (int i = 0; i < graph.num_points; i++) {
        free(graph.points[i].coordinates);
        free(graph.points[i].edges);
    }
    free(graph.points);
}

/**
 * Function to print the graph coordinates for debugging
 * 
 * @param graph The graph to print
 * @param base_num_points The number of vectors in the graph
 * @param base_num_coordinates The number of coordinates per vector
 * @param outputfd The file descriptor to write to
 */
void fprint_graph_coordinates(Graph* graph, FILE *outputfd) {
    printf("Printing graph coordinates..\n");
    
    // Iterate over each point in the graph
    for (int i = 0; i < graph->num_points; i++) {
        Point p = graph->points[i];
        
        // Print the edges of the current point
        fprintf(outputfd, " Point %d | category: %d | edges: ", p.index, p.category);
        for (int j = 0; j < p.edge_count; j++) {
            fprintf(outputfd, "%d ", p.edges[j]);
        }
        printf("\n");
        // Print the coordinates of the current point
        fprintf(outputfd, "Coordinates: ( ");
        for(int j = 0; j < graph->num_dimensions; j++) {
            if (j == graph->num_dimensions - 1) {
                fprintf(outputfd, "%f )\n\n", p.coordinates[j]);
                break;
            }
            fprintf(outputfd, "%.2f, ", p.coordinates[j]);
        }
        
        fprintf(outputfd, "\n");
    }
}


/**
 * Prints the edges of the graph for debugging
 * @param graph The graph to print
 * @param base_num_points The number of vectors in the graph
 * @param outputfd The file descriptor to write to
 */
void fprint_graph(Graph* graph, FILE *outputfd) {
    for (int i = 0; i < graph->num_points; i++) {
        Point p = graph->points[i];
        fprintf(outputfd, " Point %d position %d | category: %d | edges position on the graph: ", p.index, i, p.category);
        
        for (int j = 0; j < p.edge_count; j++) {
            fprintf(outputfd, "%d ", p.edges[j]);
        }
        fprintf(outputfd, "\n");
    }
}


/**
 * Adds an edge from the given point to the point with index `toIndex` if that edge does not already exist.
 * 
 * @param point The point to add the edge from
 * @param toIndex The index of the point to add the edge to
 */
void addEdge(Point *point, int toIndex) {
    for(int i = 0; i < point->edge_count; i++) {
        if (point->edges[i] == toIndex) return;
    }
    // printf("Adding edge from %d to %d | Edge count before adding: %d\n", point->index, toIndex, point->edge_count);
    point->edges[point->edge_count] = toIndex;
    point->edge_count += 1;
    // printf("Edge count after adding: %d\n", point->edge_count);

}

/**
 * Adds an element to a dynamic array if it is not already present.
 *
 * This function checks if the given element is already in the array.
 * If not, it reallocates memory to increase the array size by one and
 * adds the element to the end of the array. If memory reallocation fails,
 * the original array is preserved.
 *
 * @param array A pointer to the dynamic array to be modified.
 * @param size A pointer to the current size of the array, which is updated.
 * @param element The element to be added to the array.
 */

void add_to_dynamic_array(int **array, int *size, int element) {
    // printf("Adding %d to array of size %d\n", element, *size);

    if(arrayContains(*array, *size, element)) {
        // printf("Element %d already in array\n", element);
        return;
    }
    int old_size = *size;
    (*size)++;

    int *temp = *array;
    *array = realloc(*array, (*size + 1) * sizeof(int));
    if(!(*array)) {
        printf("Memory re-Allocation failed!\n");
        *array = temp;
        printf("Reverted to old array\n");
    }
    (*array)[old_size] = element;
    // printf("Array now has size %d\n", *size);

}


// Check if point `toIndex` is already in point's edges
int edgeExists(Point *point, int toIndex) {
    for (int i = 0; i < point->edge_count; i++) {
        if (point->edges[i] == toIndex) return 1;
    }
    return 0;
}


/**
 * Robust Pruning Algorithm
 * 
 * Add to V all the neighbors of p and remove p from V if it exists
 * Set reset edges of p
 * While V is not empty
 * set as P* the closest point in V to p
 * Add P* to the neighbors of p
 * if the number of neighbors of p is equal to R then break
 * for every point p' in V
 * if a * d(p*, p') <= d(p, p') then remove p' from V
 *
 * @param graph The graph containing the point p
 * @param p_index The index of the point p
 * @param V The set of points that are candidates to be neighbors of p
 * @param V_size The size of V
 * @param a The pruning parameter
 * @param R The maximum number of neighbors of p
 */
int filtered_Robust_prune(Graph *graph, int p_index, int *V, int V_size, float a, int R) {

    int toIndex;
    if(V_size == 0) {
        return 0;
    }

    // add to V all the neighbors of p and remove p from v if it exists
    for (int i = 0; i < graph->points[p_index].edge_count; i++) {
         toIndex = graph->points[p_index].edges[i];
        // Add to V all the neighbors of p
        if (!arrayContains(V, V_size, toIndex)) {
            add_to_dynamic_array(&V, &V_size, toIndex);
        }
    }

    // remove from V the point p if it exists
    int position;
    position = arrayContainsForRobustRrune(V, V_size, p_index);
    if(position != -1) {
        V[position] = V[V_size - 1];
        V_size--;
    }

    // Reset edges of p
    for (int i = 0; i < graph->points[p_index].edge_count; i++) {
        graph->points[p_index].edges[i] = -1;
    }
    graph->points[p_index].edge_count = 0;


    Point *p_star = NULL;

    // While V is not empty
    while(V_size > 0) {

        // set as P* the closest point in V to p
        int min_distance = INF;
        int min_index = -1;
        for (int i = 0; i < V_size; i++) {
            p_star = &graph->points[V[i]];
            float distance = squared_euclidean_distance(graph->points[p_index].coordinates, p_star->coordinates, graph->num_dimensions);
            if (distance < min_distance) {
                min_distance = distance;
                min_index = i;
            }
        }
        p_star = &graph->points[V[min_index]];

        addEdge(&graph->points[p_index], p_star->index);

        // if the number of neighbors of p is equal to R then break
        if (graph->points[p_index].edge_count == R) {
            break;
        }

        // for every point p' in V
        for (int i = 0; i < V_size; i++) {
            // if Fp' ^ Fp !C Fp* then continue ( since we only have one filter we check
            //                                    if the filter of p' is the same as the filter of p
            //                                    and the same as the filter of p* )
            int F_p_prime = graph->points[V[i]].category;
            int F_p = graph->points[p_index].category;
            int F_p_star = p_star->category;

            if ((F_p_prime == F_p) && (F_p_prime != F_p_star)) {
                // Not a subset → skip this p'
                continue;
            }

            // if a * d(p*, p') <= d(p, p') then remove p' from V
            // d(p*, p') = squared_euclidean_distance(graph->points[V[i]].coordinates, p_star->coordinates, graph->num_dimensions
            float DISTANCE_PSTAR_PPRIME = squared_euclidean_distance(p_star->coordinates, graph->points[V[i]].coordinates, graph->num_dimensions);
            float DISTANCE_P_PPRIME = squared_euclidean_distance(graph->points[p_index].coordinates, graph->points[V[i]].coordinates, graph->num_dimensions);
            if (a * DISTANCE_PSTAR_PPRIME <= DISTANCE_P_PPRIME) {
                V[i] = V[V_size - 1];
                V_size--;
            }
        }

    }
    return 1;
}


/**
 * Swaps the values of two int pointers.
 *
 * @param a The first int pointer.
 * @param b The second int pointer.
 */
void swap(int *a, int *b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}


/**
 * Swaps the values of two float pointers.
 *
 * @param a The first float pointer.
 * @param b The second float pointer.
 */
void swap_float(float *a, float *b) {
    float temp = *a;
    *a = *b;
    *b = temp;
}


/**
 * Sorts the given array of point indexes in ascending order of their squared Euclidean distances from the given query point Xq.
 *
 * The function first calculates the squared Euclidean distances for each point in the array and stores them in a temporary array.
 * It then uses a basic selection sort to sort both the distances array and the input array of indexes.
 * After sorting, the temporary distances array is freed.
 *
 * @param graph The graph containing the points.
 * @param array The array of point indexes to sort.
 * @param array_size The size of the array.
 * @param Xq The query point.
 */
void sort_array(Graph *graph, int *array, int array_size, float *Xq) {
    if (array_size < 2) return;
    RankedPoint local_ranked[32];
    RankedPoint *ranked = array_size <= 32 ? local_ranked :
        (RankedPoint *)malloc((size_t)array_size * sizeof(*ranked));
    if (ranked == NULL) {
        perror("Failed to allocate memory for distances");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < array_size; i++) {
        Point *point = &graph->points[array[i]];
        ranked[i].distance = squared_euclidean_distance(
            point->coordinates, Xq, graph->num_dimensions);
        ranked[i].original_position = i;
        ranked[i].point_index = array[i];
    }
    qsort(ranked, (size_t)array_size, sizeof(*ranked), compare_ranked_points);
    for (int i = 0; i < array_size; i++) array[i] = ranked[i].point_index;
    if (ranked != local_ranked) free(ranked);
}

int sort_array_based_on_dataset(DatasetInfo *dataset, int *array, int array_size, float *Xq) {
    if(dataset->datapoints == 0 || dataset == NULL) {
        return 0;
    }
    // Create an array to hold distances
    float *distances = (float *)malloc(array_size * sizeof(float));
    if (distances == NULL) {
        perror("Failed to allocate memory for distances");
        exit(EXIT_FAILURE);
    }

    // Calculate distances for each index in array and store in distances array
    for (int i = 0; i < array_size; i++) {
        int point_index = array[i];
        DataPoint *point = &dataset->datapoints[point_index];
        int dimensions = dataset->num_dimensions > 0 ? dataset->num_dimensions : 100;
        distances[i] = squared_euclidean_distance(point->vectors, Xq, dimensions);
    }

    // Sort both the distances and indexes arrays using a basic selection sort
    for (int i = 0; i < array_size - 1; i++) {
        int min_idx = i;
        for (int j = i + 1; j < array_size; j++) {
            if (distances[j] < distances[min_idx]) {
                min_idx = j;
            }
        }
        
        // Swap distances
        swap_float(&distances[i], &distances[min_idx]);
        
        // Swap corresponding indexes in the array
        swap(&array[i], &array[min_idx]);
    }

    // Free the temporary distances array
    free(distances);
    return 1;
}



/**
 * Calculates the difference between two arrays of integers, Lamda and V.
 *
 * The returned array, Lamda_minus_V, contains the elements of Lamda that are not in V.
 * The size of Lamda_minus_V is stored in *Lamda_minus_V_size.
 *
 * @param Lamda The first array of integers.
 * @param Lamda_size The size of Lamda.
 * @param V The second array of integers.
 * @param V_size The size of V.
 * @param Lamda_minus_V_size The size of the returned array.
 * @return The returned array.
 */
int *get_the_difference(int *Lamda, int Lamda_size, int *V, int V_size, int *Lamda_minus_V_size) {
    *Lamda_minus_V_size = 0;
    int *Lamda_minus_V = (int *)malloc(sizeof(int));
    if(Lamda_minus_V == NULL) {
        perror("Failed to allocate memory for Lamda_minus_V");
        exit(EXIT_FAILURE);
    }
    for(int i = 0; i < Lamda_size; i++) {
        if(!arrayContains(V, V_size, Lamda[i]) && !arrayContains(Lamda_minus_V, *Lamda_minus_V_size, Lamda[i])) {
            add_to_dynamic_array(&Lamda_minus_V, Lamda_minus_V_size, Lamda[i]);
        }
    }
    return Lamda_minus_V;
}


/**
 * Prints the elements of an integer array.
 *
 * This function iterates through the given array and prints each element
 * followed by a space. After printing all elements, it prints a newline.
 *
 * @param array Pointer to the integer array to be printed.
 * @param array_size The number of elements in the array.
 */
void printArray(int *array, int array_size) {
    for (int i = 0; i < array_size; i++) {
        printf("%d ", array[i]);
    }
    printf("\n");
}


/**
 * Performs a greedy search on the graph to find the L closest points to a given query point Xq.
 *
 * The algorithm works by selecting the point in Lamda that is closest to Xq, adding it to V, and then adding the neighbors of that point to Lamda.
 * It continues until all points in Lamda are visited or the limit L is reached.
 *
 * @param graph The graph to search.
 * @param Xq The query point.
 * @param start_index The index of the starting point of the search.
 * @param V The list of visited points.
 * @param V_size The size of V.
 * @param Lamda The list of points to consider.
 * @param Lamda_size The size of Lamda.
 * @param L The limit on the number of points to consider.
 */
void filtered_greedy_search(Graph *graph, float *Xq, int* start_index, int start_index_size, int **V, int *V_size, int **Lamda, int *Lamda_size, int L, int query_filter) {

    // Allocate initial space for V and Lamda
    *V = (int *)malloc(sizeof(int) * graph->num_points);
    *V_size = 0;
    *Lamda = (int *)malloc(sizeof(int) * graph->num_points);
    *Lamda_size = 0;


    // for s ε S : if Fs ^ Fx != 0 then add s to Lamda
    for(int i = 0 ; i < start_index_size; i++) {
        if(graph->points[start_index[i]].category == query_filter || query_filter == -1) {
            // Initialize Lamda with the start point
            add_to_dynamic_array(Lamda, Lamda_size, start_index[i]);
        }
    }


    // Create an int array that contains points that are in Lamda but not in V
    int *Lamda_minus_V;
    int Lamda_minus_V_size = 0;
    Lamda_minus_V = get_the_difference(*Lamda, *Lamda_size, *V, *V_size, &Lamda_minus_V_size);


    // for every point in Lamda_minus_V
    // calculate the distance from xq to that point
    // the one that is closest is p*
    // Take P* 's   Neighbors and add them to Lamda
    // Take P* and add it to V

    // Main loop: Continue until Lamda_minus_V is empty
    while (Lamda_minus_V_size > 0) {
        // Select the point p* from Lamda_minus_V that is closest to the query point Xq
        int closest_index = -1;
        float min_distance = FLT_MAX;
        for (int i = 0; i < Lamda_minus_V_size; i++) {
            int current_index = Lamda_minus_V[i];
            float distance = squared_euclidean_distance(graph->points[current_index].coordinates, Xq, graph->num_dimensions);
            if (distance < min_distance) {
                min_distance = distance;
                closest_index = current_index;
            }
        }
        Point *p_star = &graph->points[closest_index];

        // Add p* to V
        add_to_dynamic_array(V, V_size, p_star->index);

        // Copy the current neighbors of p* to a temp array
        int *temp_neighbors = (int *)malloc(sizeof(int) * p_star->edge_count);
        int temp_neighbors_size = p_star->edge_count;
        memcpy(temp_neighbors, p_star->edges, sizeof(int) * p_star->edge_count); 

        p_star->edge_count = 0;       

        // Keep the neighbors of p* that have at least one common filter with Xq and are not visited
        // Nout'(p*) <- ( p' ε Nout(p*) : Fs ^ Fx != 0, p' !ε V )
        for (int i = 0; i < temp_neighbors_size; i++) {
            Point *neighbor = &graph->points[temp_neighbors[i]];
            if (neighbor->category == query_filter || query_filter == -1) {
                addEdge(p_star, neighbor->index);
            }
        }

        free(temp_neighbors);

        // Add the neighbors of p* to Lamda
        // Lamda <- Lamda U Nout(p*)
        for (int i = 0; i < p_star->edge_count; i++) {
            int neighbor_index = p_star->edges[i];
            add_to_dynamic_array(Lamda, Lamda_size, neighbor_index);
        }

        // Check if |Lamda| > L
        if (*Lamda_size > L) {
            // Update Lamda to contain the L closest points to Xq
            sort_array(graph, *Lamda, *Lamda_size, Xq);
            int *temp = *Lamda;
            *Lamda_size = L;
            *Lamda = (int *)realloc(*Lamda, L * sizeof(int));
            if(*Lamda == NULL) {
                printf("Memory reallocation failed!\n");
                *Lamda = temp;
            }
        }
        
        // Update Lamda_minus_V
        free(Lamda_minus_V);
        Lamda_minus_V = NULL;
        Lamda_minus_V = get_the_difference(*Lamda, *Lamda_size, *V, *V_size, &Lamda_minus_V_size);
    }
    free(Lamda_minus_V);
}


/**
 * Checks if a node is in the visited array V
 * 
 * @param V The V array
 * @param V_size The size of the V array
 * @param node The index to search for
 * @return 1 if the node is in the array, 0 otherwise
 */
int arrayContains(int *V, int V_size, int node) {
    // Iterate through the array and check if the node is present
    if(V_size == 0) return 0;
    for (int i = 0; i < V_size; i++) {
        if (V[i] == node) {
            return 1;  // Node found
        }
    }
    return 0;  // Node not found
}
int arrayContainsForRobustRrune(int *V, int V_size, int node) {
    // Iterate through the array and check if the node is present
    if(V_size == 0) return -1;
    for (int i = 0; i < V_size; i++) {
        if (V[i] == node) {
            return i;  // Node found
        }
    }
    return -1;  // Node not found
}


/**
 * Calculates the squared Euclidean distance between two vectors of length n
 * (number of dimensions) using AVX2 for optimization.
 *
 * @param p The first vector (of length n)
 * @param q The second vector (of length n)
 * @param n The number of dimensions (length of the vectors)
 * @return The squared Euclidean distance between the two vectors
 */


/**
 * Computes the squared Euclidean distance between two vectors p and q
 * of length n using AVX2 intrinsics (8 floats at a time).
 *
 * Compile with:  gcc -mavx2 -O3 your_source.c -o your_program
 *
 * @param p pointer to the first float vector
 * @param q pointer to the second float vector
 * @param n number of elements in each vector
 * @return squared Euclidean distance
 */
float squared_euclidean_distance( float *p,  float *q, int n) {
    // 256-bit register to accumulate partial sums
    __m256 sum_vec = _mm256_setzero_ps();
    int i = 0;

    // Process 8 floats at a time
    for (; i + 8 <= n; i += 8) {
        // Load 8 floats from p and q
        __m256 p_vec = _mm256_loadu_ps(&p[i]);
        __m256 q_vec = _mm256_loadu_ps(&q[i]);

        // diff = p_vec - q_vec
        __m256 diff = _mm256_sub_ps(p_vec, q_vec);

        // sq = diff * diff
        __m256 sq = _mm256_mul_ps(diff, diff);

        // sum_vec += sq
        sum_vec = _mm256_add_ps(sum_vec, sq);
    }

    // Now we need to reduce sum_vec’s 8 lanes into a single float
    // 1) horizontal add pairs
    __m256 hsum = _mm256_hadd_ps(sum_vec, sum_vec);
    // hsum has pairs added; still 8 floats
    __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(hsum),
                               _mm256_extractf128_ps(hsum, 1));
    // sum128 now has 4 floats, each is a partial sum
    // horizontal add again
    sum128 = _mm_hadd_ps(sum128, sum128);
    // Now the low 2 floats are partial sums
    sum128 = _mm_hadd_ps(sum128, sum128);
    // The low float now has the total sum of those 8 lanes
    float total = _mm_cvtss_f32(sum128);

    // Handle leftover elements (if n is not multiple of 8)
    for (; i < n; i++) {
        float diff = p[i] - q[i];
        total += diff * diff;
    }

    return total;
}





/**
 * Calculates the medoid from a set of sampled points
 *
 * The medoid is the point from the set of sampled points which has the smallest
 * sum of distances to all other points in the set.
 *
 * @param graph The graph that contains the sampled points
 * @param sample_point_indexes The indexes of the sampled points in the graph
 * @param num_sample_points The number of sampled points
 * @return The index of the medoid in the original graph
 */
int calculate_medoid(Graph *graph, int *sample_point_indexes, int num_sample_points) {
    // printf("Calculating medoid.. \n");
    float *distance_sums = (float *)malloc(num_sample_points * sizeof(float));

    // Initialize the distance sums to zero
    for (int i = 0; i < num_sample_points; i++) {
        distance_sums[i] = 0.0;
    }


    // Loop through all pairs of sampled points and calculate the pairwise distances
    clock_t start_time, end_time;
    double time_taken;

    // Loop through all pairs of sampled points and calculate the pairwise distances
    int medoid_index = 0;
    float min_distance_sum = FLT_MAX;
    for (int i = 0; i < num_sample_points; i++) {
        start_time = clock(); // Start timing

        Point *point_i = &graph->points[sample_point_indexes[i]];

        for (int j = 0; j < num_sample_points; j++) {
            if (i != j) {
                Point *point_j = &graph->points[sample_point_indexes[j]];
                float dist = squared_euclidean_distance(point_i->coordinates, point_j->coordinates, graph->num_dimensions);
                distance_sums[i] += dist;
            }
        }

        end_time = clock(); // End timing
        time_taken = ((double)(end_time - start_time)) / CLOCKS_PER_SEC; // Calculate time taken
     //   printf("Iteration %d took %f seconds\n", i, time_taken); // Print time taken
    }

    // Find the point with the smallest sum of distances (i.e., the medoid)
    for (int i = 1; i < num_sample_points; i++) {
        if (distance_sums[i] < min_distance_sum) {
            min_distance_sum = distance_sums[i];
            medoid_index = i;
        }
    }

    // Find the point with the smallest sum of distances (i.e., the medoid)

    // for (int i = 1; i < num_sample_points; i++) {
    //     if (distance_sums[i] < min_distance_sum) {
    //         min_distance_sum = distance_sums[i];
    //         medoid_index = i;
    //     }
    // }

    // Free the allocated memory
    free(distance_sums);
    // printf("Medoid Done\n");

    // Return the index of the medoid in the original graph
    return sample_point_indexes[medoid_index];
}


/**
 * Function to randomly sample points from the graph
 *
 * @param graph The graph to sample points from
 * @param num_sample_points The number of sample points to select
 * @return An array of indices representing the sampled point indexes or NULL if an error occurs
 */
int* sample_points(Graph graph, int num_sample_points) {
    // printf("Guthering samples for medoid..\n");
    int *sample_point_indexes = (int *)calloc(num_sample_points, sizeof(int));

    if( num_sample_points > graph.num_points) {
        printf("Error: num_sample_points > graph.num_points\n");
        return NULL;
    }

    int indices[graph.num_points];
    for (int i = 0; i < graph.num_points; i++) {
        indices[i] = i;
    }

    srand(time(NULL));
    
    for (int i = graph.num_points - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        // Swap indices[i] and indices[j]
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }

    for (int i = 0; i < num_sample_points; i++) {
        sample_point_indexes[i] = indices[i];
    }
    // printf(" Sampling Done\n");

    return sample_point_indexes;
}


/**
 * Checks an array for duplicate elements
 *
 * @param array The array to check
 * @param size The size of the array
 * @return void
 *
 * This function checks the given array for any duplicate elements. If a
 * duplicate is found, it prints a message indicating the duplicate value.
 */
void check_for_duplicates(int *array, int size) {
    for (int i = 0; i < size; i++) {
        for (int j = i + 1; j < size; j++) {
            if (array[i] == array[j]) {
                printf("Duplicate found: %d\n", array[i]);
                return;
            }
        }
    }
}


void do_work(int L, float a, int R, Graph graph, int medoid_index, FilteredMethoidList *filteredMedoids, PointsPerFilter *pointsPerFilter) {
    int i = 0;
    int s_index;
    int* V = NULL;
    int *lamda = NULL;
    int lamda_size = 0;
    int V_size = 0;

    while(i < pointsPerFilter->num_points) {
        //printf("count i  %d\n", i);
        s_index = pointsPerFilter->points[i];
        /**
             * Finds the medoid from the filtered medoids that is in the same category as the given datapoint.
             * If the datapoint does not have a category, it returns the global medoid.
             *
             * @param filteredMedoids The list of filtered medoids.
             * @param datapoint The datapoint to find the medoid for.
             * @param medoid_index The global medoid index.
             * @return The index of the medoid in the same category as the datapoint, or the global medoid index if no category.
             */

        // printf("Indexing point %d\n", s_index);

        // Set as the starting index the node that is at the starting_points[category]
        int F_Fx_si = find_medoid_for_point(filteredMedoids, &graph.points[s_index], medoid_index);
        //            int *S_Fx_si = malloc(sizeof(int));
        //            S_Fx_si[0] = graph->points[F_Fx_si];
        int sp_size = 1;

        // =============== GREEDY SEARCH ================ //
        filtered_greedy_search(&graph, graph.points[s_index].coordinates, &F_Fx_si, sp_size, &V, &V_size, &lamda, &lamda_size, L, graph.points[s_index].category);

        //            printf("Edges of point %d", s_index);
        //            for (int i = 0; i < graph.points[s_index].edge_count; i++) {
        //                printf("Edge %d : ", graph.points[s_index].edges[i] );
        //            }
        // =============== ROBUST PRUNE ================ //
        filtered_Robust_prune(&graph, s_index, V, V_size, a, R);

        //            for (int i = 0; i < graph.points[s_index].edge_count; i++) {
        //                printf("Edge %d : ", graph.points[s_index].edges[i] );
        //            }

        int *new_V = NULL;
        int new_V_size = 0;

        // for every neighbor of random point p'
        for(int j = 0; j < graph.points[s_index].edge_count; j++) {

            // if | neighbor(p') U random point | > R then
            Point *P_PRIME = &graph.points[graph.points[s_index].edges[j]];

            if(P_PRIME->edge_count + 1 > R) {
                // run robustPrune(p', Neighbors of p' U random point, a, R)
                // create a new visited list that contains only the neighbors of p' and the random point
                new_V = NULL;
                new_V = (int *)malloc((P_PRIME->edge_count + 1) * sizeof(int));
                new_V_size = 0;
                for (int k = 0; k < P_PRIME->edge_count; k++) {
                    if (!arrayContains(new_V, new_V_size, P_PRIME->edges[k])) {
                        add_to_dynamic_array(&new_V, &new_V_size, P_PRIME->edges[k]);
                    }
                }
                add_to_dynamic_array(&new_V, &new_V_size, s_index);

                // run robustPrune(p', new_V, a, R)
                filtered_Robust_prune(&graph, P_PRIME->index, new_V, new_V_size, a, R);
                free(new_V);

            } else{
                // else add to neighbors of p' the random point
                addEdge(P_PRIME, s_index);
            }
        }

        // Traversed to another point of the graph
        i++;
        free(V);
        free(lamda);
        V = NULL;
        V_size = 0;
        lamda = NULL;
        lamda_size = 0;
    }
    free(V);
    free(lamda);
}

/**
 * Performs Vamana indexing on a given graph to optimize its structure.
 *
 * get the medoid of the graph
 * traverse the graph in a random way without repetitions
 * for every random point in the graph
 * run greedysearch(medoid, random point, k=1, L) to get the visited list V
 * run robustPrune(random Point, Visited list, a, R)
 * for every neighbor of random point p'
 * if | neighbor(p') U random point | > R then
 * run robustPrune(p', Neighbors of p' U random point, a, R)
 * else add to neighbors of p' the random point
 * end for
 *
 * @param graph The graph to be indexed.
 * @param L The parameter controlling the size of the visited list in the greedy search.
 * @param a The pruning parameter that influences the robustness of pruning.
 * @param R The maximum number of neighbors allowed for a point after pruning.
 * @param number_of_threads
 */
Graph filtered_vamana_indexing(DatasetInfo* dataset, int L, float a, int R, filterInfo *filterinfo, int number_of_threads) {
    printf("Starting Vamana Indexing\n");

    Graph graph = initialise_graph(dataset, R);
    printf("Graph initialised\n");

    // Calculating the medoid
    // ======= CHANGE THE PERCENTAGE OF THE SAMPLES HERE ======== //
    int percentage = 1000;
    // ========================================================== //

    int num_sample_points = graph.num_points / percentage;
    int *sample_point_indexes = sample_points(graph, num_sample_points);
    printf("before medoid\n");
    int medoid_index = calculate_medoid(&graph, sample_point_indexes, num_sample_points);
    printf("medoid index %d\n", medoid_index);
    FilteredMethoidList* filteredMedoids = get_filtered_medoids(&graph, &num_sample_points, filterinfo);
    graph.filteredMedoids = *filteredMedoids;
    graph.medoid = medoid_index;

    // traverse the graph in a random way without repetitions
    int *random_permutation = (int *) malloc(graph.num_points * sizeof(int));
    generate_random_permutation(random_permutation, graph.num_points);


    PointsPerFilter * pointsPerFilterArray = (PointsPerFilter *)malloc(sizeof(PointsPerFilter) * filterinfo->num_filters);
    for (int i = 0; i < filterinfo->num_filters; i++) {
        pointsPerFilterArray[i].points = (int *)malloc(graph.num_points * sizeof(int));
        pointsPerFilterArray[i].num_points = 0;
    }
    for(int x=0; x<graph.num_points; x++) {
        int category = graph.points[x].category;
        if(category != -1) {
            pointsPerFilterArray[category].points[pointsPerFilterArray[category].num_points] = x;
            pointsPerFilterArray[category].num_points++;
        }
    }


    // Sort pointsPerFilterArray by descending order of num_points
    for (int i = 0; i < filterinfo->num_filters - 1; i++) {
        for (int j = 0; j < filterinfo->num_filters - i - 1; j++) {
            if (pointsPerFilterArray[j].num_points < pointsPerFilterArray[j + 1].num_points) {
                PointsPerFilter temp = pointsPerFilterArray[j];
                pointsPerFilterArray[j] = pointsPerFilterArray[j + 1];
                pointsPerFilterArray[j + 1] = temp;
            }
        }
    }

    printf("i will start the parallel section\n");
    ParallelData pd;
    pd.L = L;
    pd.a = a;
    pd.R = R;
    pd.graph = &graph;
    pd.medoid_index = medoid_index;
    pd.filteredMedoids = filteredMedoids;
    pd.pointsPerFilterArray = pointsPerFilterArray;
    pd.num_filters = filterinfo->num_filters;
    pd.current_idx = 0;
    pthread_mutex_init(&pd.lock, NULL);

    // Create exactly 4 threads
    const int NUM_THREADS = 3;
    pthread_t threads[NUM_THREADS];

    // Launch them
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_create(&threads[i], NULL, worker_thread, &pd);
    }

    // Join them
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL);
    }

    pthread_mutex_destroy(&pd.lock);

    // ================================
    // End of parallel section
    // ================================

    // At this point, all filters have been processed by do_work(...)

    // Free allocations if desired
    free(random_permutation);
    for (int i = 0; i < filterinfo->num_filters; i++) {
        free(pointsPerFilterArray[i].points);
    }
    free(pointsPerFilterArray);




    // for (int i = 0; i < graph.num_points; i++) {
    //     printf("Point %d | Category: %d | Edges: ", graph.points[i].index, graph.points[i].category);
    //     for (int j = 0; j < graph.points[i].edge_count; j++) {
    //         printf("%d ", graph.points[i].edges[j]);
    //     }
    //     printf("\n");
    // }
    return graph;
}


// ==================== Stitched Vamana Indexing ==================== //


/**
 * Creates a graph with the given dataset and maximum number of edges per point.
 * Every point will have a random number of edges between 0 and max_edges, with no duplicates and no self-loops.
 * The graph will be initialized with random coordinates between 0 and 1.
 * 
 * @param dataset The dataset to use for initializing the graph
 * @param base_num_dimensions The number of dimensions of the graph
 * @param max_edges The maximum number of edges for each point in the graph
 * @return A pointer to the newly created graph
 */
Graph create_random_graph(DatasetInfo dataset, int base_num_dimensions, int max_edges) {
    // printf("Creating Random graph.. \n");
    int base_num_points = dataset.num_vectors;
    Graph graph;
    graph.points = (Point*)malloc(base_num_points * sizeof(Point));

    if (!graph.points) {
        printf("Memory allocation failed!\n");
        exit(1);
    }

    graph.num_points = base_num_points;
    graph.num_dimensions = base_num_dimensions;

    // Initialize points with vector values
    for (int i = 0; i < base_num_points; i++) {
        graph.points[i].index = dataset.datapoints[i].point_index;
        graph.points[i].category = dataset.datapoints[i].category;

        // Allocate memory for coordinates
        // graph.points[i].coordinates = (float*)malloc(base_num_dimensions * sizeof(float));
        // if (!graph.points[i].coordinates) {
        //     printf("Memory allocation failed!\n");
        //     exit(1);
        // }

        // Allocate memory for edges
        graph.points[i].edges = (int*)malloc(max_edges * sizeof(int));
        if (!graph.points[i].edges) {
            printf("Memory allocation failed!\n");
            exit(1);
        }

        // Add random edges to every point until they have max_edges, no duplicates and no self-loops
        graph.points[i].edge_count = 0; // No edges initially

        int temp_max_edges = max_edges;
        if(graph.num_points <= max_edges){
            temp_max_edges = graph.num_points - 1;
        }

        while(graph.points[i].edge_count < temp_max_edges) {
            if(graph.num_points == 1) break;
            
            int edge = rand() % base_num_points;
            if (edge != i && !arrayContains(graph.points[i].edges, graph.points[i].edge_count, edge)) {
                graph.points[i].edges[graph.points[i].edge_count] = edge;
                graph.points[i].edge_count++;
            }
        }

        // Initialize coordinates
        graph.points[i].coordinates = &dataset.datapoints[i].vectors[0];

        // for(int j = 0; j < base_num_dimensions; j++) {
        //     graph.points[i].coordinates[j] = dataset.datapoints[i].vectors[j];
        // }

    }
    // printf(" Graph Done\n");

    return graph;
}


void removeElement(int **array, int *size, int position) {
    if (position < 0 || position >= *size) {
        printf("Invalid position!\n");
        return;
    }

    // Swap the element to remove with the last element
    int temp = (*array)[position];
    (*array)[position] = (*array)[*size - 1];
    (*array)[*size - 1] = temp;

    // Decrease the size of the array
    *size = *size - 1;

    // Resize the array
    if(*size == 0){
        *array = (int *)realloc(*array, sizeof(int));
    }else{
        *array = (int *)realloc(*array, (*size) * sizeof(int));
    }
}



/**
 * Robust Pruning Algorithm
 * 
 * Add to V all the neighbors of p and remove p from V if it exists
 * Set reset edges of p
 * While V is not empty
 * set as P* the closest point in V to p
 * Add P* to the neighbors of p
 * if the number of neighbors of p is equal to R then break
 * for every point p' in V
 * if a * d(p*, p') <= d(p, p') then remove p' from V
 *
 * @param graph The graph containing the point p
 * @param p_index The index of the point p
 * @param V The set of points that are candidates to be neighbors of p
 * @param V_size The size of V
 * @param a The pruning parameter
 * @param R The maximum number of neighbors of p
 */
static void robust_prune_impl(Graph *graph, int p_index, int **V, int *V_size, float a, int R,
                              VamanaTrace *trace) {

    // Add to V all the neighbors of p and remove p from v if it exists
    for (int i = 0; i < graph->points[p_index].edge_count; i++) {
        if (trace_should_cancel(trace)) return;
        int toIndex = graph->points[p_index].edges[i];
        // Add to V all the neighbors of p
        if (!arrayContains(*V, *V_size, toIndex)) {
            add_to_dynamic_array(V, V_size, toIndex);
        }
    }

    // remove from V the point p if it exists
    int position;
    position = arrayContains(*V, *V_size, p_index);
    if(position != -1) {
        removeElement(V, V_size, position);
    }

    emit_vamana_event_with_candidates(trace, graph, VAMANA_EVENT_PRUNE_START,
                                      p_index, -1, *V_size,
                                      graph->points[p_index].edge_count,
                                      *V, *V_size);
    if (trace_should_cancel(trace)) return;

    // Reset p's existing outgoing edges before selecting the pruned neighborhood.
    emit_vamana_event(trace, graph, VAMANA_EVENT_EDGE_CLEAR, p_index, -1, *V_size, 0);
    if (trace_should_cancel(trace)) return;
    for (int i = 0; i < graph->points[p_index].edge_count; i++) {
        graph->points[p_index].edges[i] = -1;
    }
    graph->points[p_index].edge_count = 0;


    Point *p_star = NULL;

    // While V is not empty
    while(*V_size > 0) {
        if (trace_should_cancel(trace)) return;

        // set as P* the closest point in V to p
        float min_distance = FLT_MAX;
        int min_index = -1;
        for (int i = 0; i < *V_size; i++) {
            if (trace_should_cancel(trace)) return;
            p_star = &graph->points[(*V)[i]];
            float distance = squared_euclidean_distance(graph->points[p_index].coordinates, p_star->coordinates, graph->num_dimensions);
            if (distance < min_distance) {
                min_distance = distance;
                min_index = i;
            }
        }
        if (min_index < 0) break;
    
        if((*V)[min_index] != p_index){
            int selected_candidate = (*V)[min_index];
            p_star = &graph->points[selected_candidate];
            emit_vamana_event(trace, graph, VAMANA_EVENT_PRUNE_SELECT, p_index,
                              selected_candidate, *V_size, graph->points[p_index].edge_count);
            if (trace_should_cancel(trace)) return;
            // printf("Adding edge from %d -> %d\n", p_index, (*V)[min_index]);
            addEdge(&graph->points[p_index], selected_candidate);
            emit_vamana_event(trace, graph, VAMANA_EVENT_EDGE_ADD, p_index,
                              selected_candidate, *V_size, graph->points[p_index].edge_count);
            if (trace_should_cancel(trace)) return;
            // if the number of neighbors of p is equal to R then break
            if (graph->points[p_index].edge_count == R) {
                break;
            }

            // for every point p' in V
            for (int i = 0; i < *V_size; i++) {
                if (trace_should_cancel(trace)) return;
                // if a * d(p*, p') <= d(p, p') then remove p' from V
                // d(p*, p') = squared_euclidean_distance(graph->points[(*V)[i]].coordinates, p_star->coordinates, graph->num_dimensions
                float DISTANCE_PSTAR_PPRIME = squared_euclidean_distance(p_star->coordinates, graph->points[(*V)[i]].coordinates, graph->num_dimensions);
                float DISTANCE_P_PPRIME = squared_euclidean_distance(graph->points[p_index].coordinates, graph->points[(*V)[i]].coordinates, graph->num_dimensions);
                if (a * DISTANCE_PSTAR_PPRIME <= DISTANCE_P_PPRIME) {
                    if ((*V)[i] != selected_candidate) {
                        emit_pruned_candidate(trace, graph, p_index, (*V)[i],
                                              selected_candidate, *V_size,
                                              graph->points[p_index].edge_count);
                        if (trace_should_cancel(trace)) return;
                    }
                    removeElement(V, V_size, i);
                }
            }
        }else{
            removeElement(V, V_size, min_index);
        }

    }
    
}

void robustPrune(Graph *graph, int p_index, int **V, int *V_size, float a, int R) {
    robust_prune_impl(graph, p_index, V, V_size, a, R, NULL);
}

/**
 * Performs a greedy search on the graph to find the L closest points to a given query point Xq.
 *
 * The algorithm works by selecting the point in Lamda that is closest to Xq, adding it to V, and then adding the neighbors of that point to Lamda.
 * It continues until all points in Lamda are visited or the limit L is reached.
 *
 * @param graph The graph to search.
 * @param Xq The query point.
 * @param start_index The index of the starting point of the search.
 * @param V The list of visited points.
 * @param V_size The size of V.
 * @param Lamda The list of points to consider.
 * @param Lamda_size The size of Lamda.
 * @param L The limit on the number of points to consider.
 */
static void greedy_search_impl(Graph *graph, float *Xq, int start_index, int **V, int *V_size,
                               int **Lamda, int *Lamda_size, int L, VamanaTrace *trace,
                               VertexLocks *locks) {

    if (L < 0) L = 0;
    int maximum = graph->num_points > 0 ? graph->num_points : 1;
    int initial_capacity = L > 16 ? 16 : (L > 0 ? L : 1);
    if (initial_capacity > maximum) initial_capacity = maximum;
    enum { GREEDY_VISITED = 1, GREEDY_IN_LAMDA = 2 };
    size_t membership_capacity = 16;
    size_t membership_used = 0;
    GreedyMembershipSlot *membership = (GreedyMembershipSlot *)calloc(
        membership_capacity, sizeof(*membership));
    *V = (int *)malloc((size_t)initial_capacity * sizeof(**V));
    *Lamda = (int *)malloc((size_t)initial_capacity * sizeof(**Lamda));
    int V_capacity = initial_capacity;
    int Lamda_capacity = initial_capacity;
    *V_size = 0;
    *Lamda_size = 0;
    if (!membership || !*V || !*Lamda) {
        fprintf(stderr, "Memory allocation failed during greedy search.\n");
        free(membership);
        free(*V);
        free(*Lamda);
        *V = NULL;
        *Lamda = NULL;
        return;
    }

    if (start_index >= 0 && start_index < graph->num_points) {
        (*Lamda)[(*Lamda_size)++] = start_index;
        GreedyMembershipSlot *slot = get_greedy_membership_slot(
            &membership, &membership_capacity, &membership_used, start_index);
        if (!slot) {
            fprintf(stderr, "Memory allocation failed during greedy search.\n");
            free(membership);
            free(*V);
            free(*Lamda);
            *V = NULL;
            *Lamda = NULL;
            *V_size = 0;
            *Lamda_size = 0;
            return;
        }
        slot->flags |= GREEDY_IN_LAMDA;
    }

    // The membership index avoids rebuilding Lamda\V and linearly searching both sets.
    for (;;) {
        if (trace_should_cancel(trace)) break;
        int closest_index = -1;
        float min_distance = FLT_MAX;
        int frontier_size = 0;
        for (int i = 0; i < *Lamda_size; i++) {
            if (trace_should_cancel(trace)) break;
            int current_index = (*Lamda)[i];
            GreedyMembershipSlot *slot = find_greedy_membership_slot(
                membership, membership_capacity, current_index);
            if (slot->flags & GREEDY_VISITED) continue;
            frontier_size++;
            float distance = squared_euclidean_distance(
                graph->points[current_index].coordinates, Xq, graph->num_dimensions);
            if (distance < min_distance) {
                min_distance = distance;
                closest_index = current_index;
            }
        }
        if (trace_should_cancel(trace) || closest_index < 0) break;
        Point *p_star = &graph->points[closest_index];
        emit_vamana_event(trace, graph, VAMANA_EVENT_SEARCH_VISIT,
                          trace ? trace->current_point : -1, closest_index,
                          frontier_size, *V_size + 1);
        if (trace_should_cancel(trace)) break;

        if (!reserve_int_array(V, &V_capacity, *V_size + 1, maximum)) {
            fprintf(stderr, "Memory allocation failed during greedy search.\n");
            break;
        }
        GreedyMembershipSlot *visited_slot = find_greedy_membership_slot(
            membership, membership_capacity, closest_index);
        (*V)[(*V_size)++] = closest_index;
        visited_slot->flags |= GREEDY_VISITED;

        int stack_edges[256];
        int *local_edges = stack_edges;
        int local_edge_count = 0;
        if (locks) {
            lock_vertex(locks, closest_index);
            local_edge_count = p_star->edge_count;
            if (local_edge_count > 256) {
                local_edges = (int *)malloc((size_t)local_edge_count * sizeof(int));
                if (!local_edges) local_edge_count = 0;
            }
            if (local_edge_count > 0) {
                memcpy(local_edges, p_star->edges, (size_t)local_edge_count * sizeof(int));
            }
            unlock_vertex(locks, closest_index);
        } else {
            local_edges = p_star->edges;
            local_edge_count = p_star->edge_count;
        }

        int allocation_failed = 0;
        for (int i = 0; i < local_edge_count; i++) {
            if (trace_should_cancel(trace)) break;
            int neighbor_index = local_edges[i];
            if (neighbor_index < 0 || neighbor_index >= graph->num_points) continue;
            GreedyMembershipSlot *slot = find_greedy_membership_slot(
                membership, membership_capacity, neighbor_index);
            if (slot->occupied && (slot->flags & GREEDY_IN_LAMDA)) continue;
            if (!reserve_int_array(Lamda, &Lamda_capacity, *Lamda_size + 1, maximum)) {
                allocation_failed = 1;
                break;
            }
            slot = get_greedy_membership_slot(
                &membership, &membership_capacity, &membership_used, neighbor_index);
            if (!slot) {
                allocation_failed = 1;
                break;
            }
            (*Lamda)[(*Lamda_size)++] = neighbor_index;
            slot->flags |= GREEDY_IN_LAMDA;
        }
        if (locks && local_edges != stack_edges) {
            free(local_edges);
        }
        if (allocation_failed) {
            fprintf(stderr, "Memory allocation failed during greedy search.\n");
            break;
        }
        if (trace_should_cancel(trace)) break;

        if (*Lamda_size > L) {
            int old_size = *Lamda_size;
            sort_array(graph, *Lamda, *Lamda_size, Xq);
            for (int i = L; i < old_size; i++) {
                GreedyMembershipSlot *slot = find_greedy_membership_slot(
                    membership, membership_capacity, (*Lamda)[i]);
                slot->flags &= (unsigned char)~GREEDY_IN_LAMDA;
            }
            *Lamda_size = L;
        }
    }
    free(membership);
}

void greedy_search(Graph *graph, float *Xq, int start_index, int **V, int *V_size,
                   int **Lamda, int *Lamda_size, int L) {
    greedy_search_impl(graph, Xq, start_index, V, V_size, Lamda, Lamda_size, L, NULL, NULL);
}

/**
 * Pure-compute robust prune: ranks candidates by distance to p_index once and sweeps
 * in distance order without reallocations or redundant distance recalculations.
 */
static int compute_pruned_neighbors(const Graph *graph, int p_index,
                                    const int *candidates, int cand_count,
                                    float a, int R, int *out_edges) {
    if (!graph || p_index < 0 || p_index >= graph->num_points || R <= 0 || cand_count <= 0) {
        return 0;
    }

    RankedPoint local_ranked[256];
    RankedPoint *ranked = cand_count <= 256 ? local_ranked :
        (RankedPoint *)malloc((size_t)cand_count * sizeof(*ranked));
    if (!ranked) return 0;

    float *p_coords = graph->points[p_index].coordinates;
    int dims = graph->num_dimensions;
    int unique_count = 0;
    for (int i = 0; i < cand_count; i++) {
        int cand = candidates[i];
        if (cand < 0 || cand >= graph->num_points || cand == p_index) continue;
        ranked[unique_count].distance = squared_euclidean_distance(
            p_coords, graph->points[cand].coordinates, dims);
        ranked[unique_count].original_position = unique_count;
        ranked[unique_count].point_index = cand;
        unique_count++;
    }
    if (unique_count == 0) {
        if (ranked != local_ranked) free(ranked);
        return 0;
    }

    qsort(ranked, (size_t)unique_count, sizeof(*ranked), compare_ranked_points);

    unsigned char local_active[256];
    unsigned char *active = unique_count <= 256 ? local_active :
        (unsigned char *)malloc((size_t)unique_count * sizeof(*active));
    if (!active) {
        if (ranked != local_ranked) free(ranked);
        return 0;
    }
    memset(active, 1, (size_t)unique_count);

    int out_count = 0;
    for (int i = 0; i < unique_count; i++) {
        if (!active[i]) continue;
        int p_star_idx = ranked[i].point_index;
        out_edges[out_count++] = p_star_idx;
        if (out_count >= R) break;

        float *p_star_coords = graph->points[p_star_idx].coordinates;
        for (int j = i + 1; j < unique_count; j++) {
            if (!active[j]) continue;
            int p_prime_idx = ranked[j].point_index;
            if (p_prime_idx == p_star_idx) {
                active[j] = 0;
                continue;
            }
            float d_star_prime = squared_euclidean_distance(
                p_star_coords, graph->points[p_prime_idx].coordinates, dims);
            if (a * d_star_prime <= ranked[j].distance) {
                active[j] = 0;
            }
        }
    }

    if (active != local_active) free(active);
    if (ranked != local_ranked) free(ranked);
    return out_count;
}

Graph vamana_prepare_graph_seeded(DatasetInfo dataset, int R, uint64_t seed,
                                  int *out_medoid, int **out_perm) {
    int dimensions = dataset.num_dimensions > 0 ? dataset.num_dimensions : 100;
    int base_num_points = dataset.num_vectors;
    uint64_t rng = seed ? seed : UINT64_C(0x9e3779b97f4a7c15);

    Graph graph;
    memset(&graph, 0, sizeof(graph));
    graph.num_points = base_num_points;
    graph.num_dimensions = dimensions;
    graph.points = base_num_points > 0
        ? (Point *)malloc((size_t)base_num_points * sizeof(Point))
        : NULL;
    if (base_num_points > 0 && !graph.points) {
        perror("Memory allocation failed preparing Vamana graph");
        exit(EXIT_FAILURE);
    }

    int edge_cap = R > 0 ? R : 1;
    int temp_max_edges = R > 0 ? R : 0;
    if (base_num_points <= temp_max_edges) {
        temp_max_edges = base_num_points > 0 ? base_num_points - 1 : 0;
    }

    for (int i = 0; i < base_num_points; i++) {
        graph.points[i].index = dataset.datapoints[i].point_index;
        graph.points[i].category = dataset.datapoints[i].category;
        graph.points[i].coordinates = &dataset.datapoints[i].vectors[0];
        graph.points[i].edges = (int *)malloc((size_t)edge_cap * sizeof(int));
        if (!graph.points[i].edges) {
            perror("Memory allocation failed for graph edges");
            exit(EXIT_FAILURE);
        }
        graph.points[i].edge_count = 0;

        if (base_num_points <= 1 || temp_max_edges <= 0) continue;

        if (temp_max_edges >= base_num_points - 1) {
            for (int k = 0; k < base_num_points && graph.points[i].edge_count < temp_max_edges; k++) {
                if (k == i) continue;
                graph.points[i].edges[graph.points[i].edge_count++] = k;
            }
        } else {
            while (graph.points[i].edge_count < temp_max_edges) {
                int edge = (int)(splitmix64_next(&rng) % (uint64_t)base_num_points);
                if (edge != i && !arrayContains(graph.points[i].edges,
                                                graph.points[i].edge_count, edge)) {
                    graph.points[i].edges[graph.points[i].edge_count++] = edge;
                }
            }
        }
    }

    int medoid = base_num_points > 0
        ? (int)(splitmix64_next(&rng) % (uint64_t)base_num_points)
        : -1;
    graph.medoid = medoid;
    if (out_medoid) *out_medoid = medoid;

    if (out_perm) {
        if (base_num_points <= 1 || base_num_points < R || R <= 0) {
            *out_perm = NULL;
        } else {
            int *perm = (int *)malloc((size_t)base_num_points * sizeof(int));
            if (!perm) {
                perror("Memory allocation failed for Vamana permutation");
                exit(EXIT_FAILURE);
            }
            for (int i = 0; i < base_num_points; i++) perm[i] = i;
            for (int i = base_num_points - 1; i > 0; i--) {
                int j = (int)(splitmix64_next(&rng) % (uint64_t)(i + 1));
                int tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
            }
            *out_perm = perm;
        }
    }

    return graph;
}

void vamana_index_point_locked(Graph *graph, int s_index, int medoid_index,
                               int L, float a, int R, VertexLocks *locks) {
    if (!graph || s_index < 0 || s_index >= graph->num_points || R <= 0) return;

    int *V = NULL;
    int *lamda = NULL;
    int V_size = 0;
    int lamda_size = 0;

    greedy_search_impl(graph, graph->points[s_index].coordinates, medoid_index,
                       &V, &V_size, &lamda, &lamda_size, L, NULL, locks);
    free(lamda);
    if (!V) return;

    /* Snapshot s_index's current edges under its single lock, then prune unlocked. */
    int stack_old[256];
    int *old_edges = stack_old;
    int old_count = 0;
    lock_vertex(locks, s_index);
    old_count = graph->points[s_index].edge_count;
    if (old_count > 256) {
        old_edges = (int *)malloc((size_t)old_count * sizeof(int));
        if (!old_edges) old_count = 0;
    }
    if (old_count > 0) {
        memcpy(old_edges, graph->points[s_index].edges, (size_t)old_count * sizeof(int));
    }
    unlock_vertex(locks, s_index);

    int total_cand = V_size + old_count;
    int stack_cand[1024];
    int *combined = total_cand <= 1024 ? stack_cand :
        (int *)malloc((size_t)total_cand * sizeof(int));
    int stack_out[256];
    int *out_edges = R <= 256 ? stack_out :
        (int *)malloc((size_t)R * sizeof(int));

    int out_count = 0;
    if (combined && out_edges) {
        if (V_size > 0) memcpy(combined, V, (size_t)V_size * sizeof(int));
        if (old_count > 0) memcpy(combined + V_size, old_edges, (size_t)old_count * sizeof(int));
        out_count = compute_pruned_neighbors(
            graph, s_index, combined, total_cand, a, R, out_edges);

        lock_vertex(locks, s_index);
        if (out_count > 0) {
            memcpy(graph->points[s_index].edges, out_edges, (size_t)out_count * sizeof(int));
        }
        graph->points[s_index].edge_count = out_count;
        unlock_vertex(locks, s_index);
    }

    if (old_edges != stack_old) free(old_edges);
    if (combined != stack_cand) free(combined);
    free(V);

    if (!out_edges) return;

    int stack_back_cand[256];
    int stack_back_out[256];
    int *back_cand = (R + 1) <= 256 ? stack_back_cand :
        (int *)malloc((size_t)(R + 1) * sizeof(int));
    int *back_out = R <= 256 ? stack_back_out :
        (int *)malloc((size_t)R * sizeof(int));

    if (back_cand && back_out) {
        for (int j = 0; j < out_count; j++) {
            int p_prime_idx = out_edges[j];
            if (p_prime_idx < 0 || p_prime_idx >= graph->num_points || p_prime_idx == s_index) {
                continue;
            }
            Point *p_prime = &graph->points[p_prime_idx];
            int need_prune = 0;
            int back_count = 0;

            lock_vertex(locks, p_prime_idx);
            int already = edgeExists(p_prime, s_index);
            if (!already) {
                if (p_prime->edge_count < R) {
                    p_prime->edges[p_prime->edge_count++] = s_index;
                } else {
                    int ec = p_prime->edge_count;
                    if (ec > R) ec = R;
                    memcpy(back_cand, p_prime->edges, (size_t)ec * sizeof(int));
                    back_cand[ec] = s_index;
                    back_count = ec + 1;
                    need_prune = 1;
                }
            }
            unlock_vertex(locks, p_prime_idx);

            if (need_prune) {
                int back_out_count = compute_pruned_neighbors(
                    graph, p_prime_idx, back_cand, back_count, a, R, back_out);
                lock_vertex(locks, p_prime_idx);
                if (back_out_count > 0) {
                    memcpy(p_prime->edges, back_out, (size_t)back_out_count * sizeof(int));
                }
                p_prime->edge_count = back_out_count;
                unlock_vertex(locks, p_prime_idx);
            }
        }
    }

    if (back_cand != stack_back_cand) free(back_cand);
    if (back_out != stack_back_out) free(back_out);
    if (out_edges != stack_out) free(out_edges);
}

Graph vamana_indexing_fast(DatasetInfo dataset, int L, float a, int R, uint64_t seed) {
    int medoid_index = -1;
    int *perm = NULL;
    Graph graph = vamana_prepare_graph_seeded(dataset, R, seed, &medoid_index, &perm);
    if (perm) {
        for (int i = 0; i < graph.num_points; i++) {
            vamana_index_point_locked(&graph, perm[i], medoid_index, L, a, R, NULL);
        }
        free(perm);
    }
    return graph;
}

/**
 * Performs Vamana indexing on a given graph to optimize its structure.
 *
 * get the medoid of the graph
 * traverse the graph in a random way without repetitions
 * for every random point in the graph
 * run greedysearch(medoid, random point, k=1, L) to get the visited list V
 * run robustPrune(random Point, Visited list, a, R)
 * for every neighbor of random point p'
 * if | neighbor(p') U random point | > R then
 * run robustPrune(p', Neighbors of p' U random point, a, R)
 * else add to neighbors of p' the random point
 * end for
 *
 * @param dataset The dataset to be indexed.
 * @param L The parameter controlling the size of the visited list in the greedy search.
 * @param a The pruning parameter that influences the robustness of pruning.
 * @param R The maximum number of neighbors allowed for a point after pruning.
 */
Graph vamana_indexing_observed(DatasetInfo dataset, int L, float a, int R,
                               GraphObserver *observer) {

    // Initialize a random graph from the dataset
    int dimensions = dataset.num_dimensions > 0 ? dataset.num_dimensions : 100;
    Graph graph = create_random_graph(dataset, dimensions, R);
    VamanaTrace trace;
    trace.observer = observer;
    trace.filter_category = graph.num_points > 0 ? graph.points[0].category : -1;
    trace.current_point = -1;
    trace.completed_points = 0;
    trace.total_points = graph.num_points;
    emit_vamana_event(&trace, &graph, VAMANA_EVENT_GRAPH_READY, -1, -1, 0, 0);
    if (trace_should_cancel(&trace)) return graph;
    if (graph.num_points <= 0) {
        emit_vamana_event(&trace, &graph, VAMANA_EVENT_INDEX_DONE, -1, -1, 0, 0);
        return graph;
    }


    // Calculating the medoid
    // ======= CHANGE THE PERCENTAGE OF THE SAMPLES HERE ======== //
    int percentage = 0;
    // ========================================================== //
    int medoid_index;

    if(percentage > 0 && percentage <= 100){
        int num_sample_points = (int)ceil((double)graph.num_points * (percentage / 100.0));
        int *sample_point_indexes = sample_points(graph, num_sample_points);
        if(sample_point_indexes == NULL) {
            printf("Error: sample_points returned NULL\n");
            exit(1);
        }

        medoid_index = calculate_medoid(&graph, sample_point_indexes, num_sample_points);       // Position in the graph
    }else{
        medoid_index = rand() % graph.num_points;                                   // Random index
    }

    trace.current_point = medoid_index;
    emit_vamana_event(&trace, &graph, VAMANA_EVENT_START_POINT, medoid_index, -1, 0, 0);
    if (trace_should_cancel(&trace)) return graph;
    if (graph.num_points < R) {
        emit_vamana_event(&trace, &graph, VAMANA_EVENT_INDEX_DONE, -1, -1, 0,
                          graph.num_points);
        return graph;
    }

    // int temp_medoid_index = graph.points[medoid_index].index;                                   // Actual index
    // traverse the graph in a random way without repetitions
    bool *shuffled_point_indexes = (bool *)calloc(graph.num_points, sizeof(bool));
    int s_index;
    int i=0;
    int* V = NULL;
    int *lamda = NULL;
    int lamda_size = 0;
    int V_size = 0;
    
    while(i < graph.num_points && !trace_should_cancel(&trace)) {
        s_index = rand() % graph.num_points;
        if (!shuffled_point_indexes[s_index]) {
            shuffled_point_indexes[s_index] = true;
            trace.current_point = s_index;
            emit_vamana_event(&trace, &graph, VAMANA_EVENT_POINT_START, s_index, -1,
                              0, i);
            if (trace_should_cancel(&trace)) break;
            // printf("Indexing graph %d point %d | %d / %d\n", graph.points[s_index].category, s_index, i, graph.num_points);

            // =============== GREEDY SEARCH ================ //
            greedy_search_impl(&graph, graph.points[s_index].coordinates, medoid_index,
                               &V, &V_size, &lamda, &lamda_size, L, &trace, NULL);
            if (trace_should_cancel(&trace)) break;
            // =============== ROBUST PRUNE ================ //

            // printf("\nV before Robust Prune\n");
            // printArray(V, V_size);

            robust_prune_impl(&graph, s_index, &V, &V_size, a, R, &trace);
            if (trace_should_cancel(&trace)) break;

            // printf("\nV After Robust Prune\n");
            // printArray(V, V_size);

            int *new_V = NULL;
            int new_V_size = 0;
            
            // for every neighbor of random point p'
            for(int j = 0; j < graph.points[s_index].edge_count; j++) {
                if (trace_should_cancel(&trace)) break;

                // if | neighbor(p') U random point | > R then
                Point *P_PRIME = &graph.points[graph.points[s_index].edges[j]];
                int P_PRIME_graph_position = graph.points[s_index].edges[j];
                
                if(P_PRIME->edge_count + 1 > R) {
                    // run robustPrune(p', Neighbors of p' U random point, a, R)
                    // create a new visited list that contains only the neighbors of p' and the random point
                    new_V = NULL;
                    new_V = (int *) malloc((P_PRIME->edge_count + 1) * sizeof(int));
                    new_V_size = 0;
                    for (int k = 0; k < P_PRIME->edge_count; k++) {
                        if (!arrayContains(new_V, new_V_size, P_PRIME->edges[k])) {
                            add_to_dynamic_array(&new_V, &new_V_size, P_PRIME->edges[k]);
                        }
                    }
                    add_to_dynamic_array(&new_V, &new_V_size, s_index);

                    // run robustPrune(p', new_V, a, R)
                    robust_prune_impl(&graph, P_PRIME_graph_position, &new_V, &new_V_size,
                                      a, R, &trace);
                    if (trace_should_cancel(&trace)) break;
                    
                } else{
                    // else add to neighbors of p' the random point
                    int had_edge = edgeExists(P_PRIME, s_index);
                    addEdge(P_PRIME, s_index);
                    if (!had_edge) {
                        emit_vamana_event(&trace, &graph, VAMANA_EVENT_EDGE_ADD,
                                          P_PRIME_graph_position, s_index,
                                          P_PRIME->edge_count, P_PRIME->edge_count);
                    }
                }
            }
            // Traversed to another point of the graph
            i++;
            trace.completed_points = i;
            emit_vamana_event(&trace, &graph, VAMANA_EVENT_POINT_DONE, s_index, -1,
                              graph.points[s_index].edge_count, i);
            free(new_V);
            free(V);
            V = NULL;
            V_size = 0;
            free(lamda);
            lamda = NULL;
            lamda_size = 0;
        }

    }
    free(V);
    free(lamda);            
    free(shuffled_point_indexes);
    if (!trace_should_cancel(&trace)) {
        emit_vamana_event(&trace, &graph, VAMANA_EVENT_INDEX_DONE, -1, -1, 0,
                          graph.num_points);
    }
    return graph;
}

Graph vamana_indexing(DatasetInfo dataset, int L, float a, int R) {
    return vamana_indexing_observed(dataset, L, a, R, NULL);
}

FilteredMethoidList * get_filtered_medoids(Graph *graph, int *t, filterInfo *filterInfo)
{
    Point **groupedData = malloc(filterInfo->num_filters * sizeof(Point*));
    for (int i = 0; i < filterInfo->num_filters; i++) {
        groupedData[i] = malloc(filterInfo->filtersPoints[i].count * sizeof(Point));
    }

    int *current_position = (int *)calloc(filterInfo->num_filters, sizeof(int));
    printf("split the data into categories\n");
    for (int i = 0; i < graph->num_points; i++) {
        int category = graph->points[i].category;
        for (int j = 0; j < filterInfo->num_filters; j++) {
            if (filterInfo->filtersPoints[j].filter_index == category) {
                groupedData[j][current_position[j]++] = graph->points[i];
                break;
            }
        }
    }
    printf("split the data into categories done\n");

    free(current_position);

    // // Print all the categories for each point in groupedData
    // for (int i = 0; i < filterInfo->num_filters; i++) {
    //     printf("Filter %d:\n", filterInfo->filtersPoints[i].filter_index);
    //     for (int j = 0; j < filterInfo->filtersPoints[i].count; j++) {
    //         printf("Point %d: Category %d\n", groupedData[i][j].index, groupedData[i][j].category);
    //     }
    // }

    FilteredMethoidList* filteredMedoids = malloc(sizeof(FilteredMethoidList));

    filteredMedoids->metoids = findClosestDataPoints(
        groupedData, filterInfo, filterInfo->num_filters, *t, graph->num_dimensions);
    filteredMedoids->size=filterInfo->num_filters;


    for (int i = 0; i < filterInfo->num_filters; i++) {
        free(groupedData[i]);
    }
    free(groupedData);

    return filteredMedoids;
}

void generate_random_permutation(int *perm, int n) {
    for (int i = 0; i < n; i++) {
        perm[i] = i;
    }
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int temp = perm[i];
        perm[i] = perm[j];
        perm[j] = temp;
    }
}



FilteredMedoid* findClosestDataPoints(Point **groupedData, filterInfo *filterInfo,
                                      int numCategories, int t, int dimensions) {
    FilteredMedoid*closestPoints = malloc(numCategories * sizeof(FilteredMedoid));
    srand(time(NULL)); // Seed for random permutation

    for (int cat = 0; cat < numCategories; cat++) {
        //printf("i am in finding the category %d from a total %d with number of elements %d\n", cat,numCategories,filterInfo->filtersPoints[cat].count);
        int groupSize = filterInfo->filtersPoints[cat].count;
        if (groupSize == 0) continue;

        // If the category has only one element, directly assign its index as the medoid
        if (groupSize == 1) {
            closestPoints[cat].index = groupedData[cat][0].index;
            closestPoints[cat].category = groupedData[cat][0].category;
            continue;
        }

        // Adjust the permutation size to be the minimum of `groupSize` and `t`
        int permSize = groupSize < t ? groupSize : t;

        //printf("permSize %d\n", permSize);
        int *randomPermutation = malloc(permSize * sizeof(int));
        generate_random_permutation(randomPermutation, permSize);

        double minDistance = DBL_MAX;
        int closestIndex = -1;

        for (int i = 0; i < permSize; i++) {
            int permIndex = randomPermutation[i];
            float *permVector = groupedData[cat][permIndex].coordinates;

            double totalDistance = 0.0;
            for (int j = 0; j < groupSize; j++) {
                if (j == permIndex) continue;
                float *currentVector = groupedData[cat][j].coordinates;
                totalDistance += squared_euclidean_distance(permVector, currentVector, dimensions);
            }

            if (totalDistance < minDistance) {
                minDistance = totalDistance;
                closestIndex = permIndex;
            }
        }

        // Store the index and category of the closest DataPoint for this category
        closestPoints[cat].index = groupedData[cat][closestIndex].index;
        closestPoints[cat].category = groupedData[cat][closestIndex].category;
        if (randomPermutation != NULL) {
        free(randomPermutation);
        }
    }

    return closestPoints;
}

int find_medoid_for_point(FilteredMethoidList* filteredMedoids, Point* datapoint, int medoid_index)
{
    if (datapoint->category == -1) {
        return medoid_index;
    }

    for (int i = 0; i < filteredMedoids->size; i++) {
        if (filteredMedoids->metoids[i].category == datapoint->category) {
            return filteredMedoids->metoids[i].index;
        }
    }

    return medoid_index;
}

/**
 * Stitched Vamana Indexing
 *
 * This algorithm is a combination of multiple Vamana indexing.
 * It takes a dataset and divides it into multiple sub datasets, each one
 * corresponding to a filter.
 * For each sub dataset, it runs the Vamana algorithm, and then it takes the
 * visited list of each filter and runs the filteredRobustPrune algorithm.
 *
 * @param dataset The dataset to be indexed.
 * @param L_small The parameter controlling the size of the visited list in the greedy search.
 * @param a The pruning parameter that influences the robustness of pruning.
 * @param R_small The maximum number of neighbors allowed for a point after pruning.
 * @param R_stitched The maximum number of neighbors allowed for a point after pruning.
 * @return The graph with the indexed points.
 */
Graph* stitched_vamana_indexing(DatasetInfo* dataset, int L_small, float a, int R_small) {
    
    printf("Stitched Vamana Indexing: ");
    fflush(stdout);
    // Graph stitched_graph = initialise_graph(dataset, R_small);


    Graph *filter_graph = (Graph *)malloc(dataset->filterInfo.num_filters * sizeof(Graph));
    if(filter_graph == NULL){
        printf("Memory allocation failed filter_graph!\n");
        exit(1);
    }

    DatasetInfo *filter_dataset = (DatasetInfo *)malloc(dataset->filterInfo.num_filters * sizeof(DatasetInfo));
    if(filter_dataset == NULL){
        printf("Memory allocation failed filter_set!\n");
        exit(1);
    }

    // Find all the indexed with that filter
    for( int i = 0; i < dataset->filterInfo.num_filters; i++){

        // Find all the points fo each filter
        filter_dataset[i].num_vectors = dataset->filterInfo.filtersPoints[i].count;
        filter_dataset[i].num_dimensions = dataset->num_dimensions > 0 ? dataset->num_dimensions : 100;
        filter_dataset[i].datapoints = (DataPoint *)calloc(filter_dataset[i].num_vectors, sizeof(DataPoint));
        if(filter_dataset[i].datapoints == NULL){
            printf("Memory allocation failed filter_dataset.datapoint!\n");
            exit(1);
        }

        for(int j = 0; j < filter_dataset[i].num_vectors; j++){
            int filter_point_index = dataset->filterInfo.filtersPoints[i].point_indexes[j];
            filter_dataset[i].datapoints[j].category = dataset->datapoints[filter_point_index].category;
            filter_dataset[i].datapoints[j].point_index = dataset->datapoints[dataset->filterInfo.filtersPoints[i].point_indexes[j]].point_index;
            filter_dataset[i].datapoints[j].timestamp = dataset->datapoints[dataset->filterInfo.filtersPoints[i].point_indexes[j]].timestamp;
            filter_dataset[i].datapoints[j].vectors = &dataset->datapoints[dataset->filterInfo.filtersPoints[i].point_indexes[j]].vectors[0];
            // for(int k = 0; k < 100; k++){
            //     filter_dataset[i].datapoints[j].vectors[k] = dataset->datapoints[dataset->filterInfo.filtersPoints[i].point_indexes[j]].vectors[k];
            // }

        }

        // For each filter, run the vamana algorithm
        filter_graph[i] = vamana_indexing(filter_dataset[i], L_small, a, R_small);

    }

    // Stitch the graphs

    // for(int i = 0; i < stitched_graph.num_points; i++){
    //     printf("Running filteredRobustPrune for point: %d\n", i);
    //     // Run the filteredRobustPrune algorithm
    //     // void filtered_Robust_prune(Graph *graph, int p_index, int *V, int V_size, float a, int R)
    //     int u_index = stitched_graph.points[i].index;
    //     int *V = stitched_graph.points[u_index].edges;
    //     int V_size = stitched_graph.points[u_index].edge_count;
    //     filtered_Robust_prune(filter_graph, u_index, V, V_size, a, R_stitched);
    //     printf("Finished running filteredRobustPrune for point: %d\n", i);
    // }

    for(int i = 0; i < dataset->filterInfo.num_filters; i++){
        free(filter_dataset[i].datapoints);
    }
    free(filter_dataset);
    printf("Done.\n");
    fflush(stdout);
    // Return array of graphs
    return filter_graph;
}


// ============= Functions that can be used if we have multiple filters ============= //

// /**
//  * Computes the intersection of two sets.
//  *
//  * @param set1 The first set
//  * @param set1_size The size of the first set
//  * @param set2 The second set
//  * @param set2_size The size of the second set
//  * @param intersection The computed intersection
//  * @return The size of the intersection
//  */
// int compute_intersection(int *set1, int set1_size, int *set2, int set2_size, int *intersection) {
//     int k = 0; // Counter for the intersection
//     for (int i = 0; i < set1_size; i++) {
//         if (arrayContains(set2, set2_size, set1[i])) {
//             intersection[k++] = set1[i];
//         }
//     }
//     return k; // Return the size of the intersection
// }


// /**
//  * Checks if any element of the intersection of two sets is not present in the third set
//  * @param intersection The intersection of two sets
//  * @param intersection_size The size of the intersection
//  * @param set3 The third set
//  * @param set3_size The size of set3
//  * @return true if any element of intersection is not in set3, false if all elements of intersection are in set3
//  */
// bool is_not_subset(int *intersection, int intersection_size, int *set3, int set3_size) {
//     for (int i = 0; i < intersection_size; i++) {
//         if (!arrayContains( set3, set3_size, intersection[i])) {
//             return true; // Found an element in intersection that is not in set3
//         }
//     }
//     return false; // All elements of intersection are in set3
// }

// ============= END Functions that can be used if we have multiple filters ============= //
void *worker_thread(void *arg)
{
    ParallelData *pd = (ParallelData *)arg;

    while (true) {
        // 1. Lock the mutex to safely increment current_idx
        pthread_mutex_lock(&pd->lock);

        int x = pd->current_idx;
        if (x >= pd->num_filters) {
            // No more filters to process
            pthread_mutex_unlock(&pd->lock);
            break;
        }
        pd->current_idx++; // increment so next thread sees the next filter
        pthread_mutex_unlock(&pd->lock);

        // 2. We have a valid filter index
        PointsPerFilter pointPerFilter = pd->pointsPerFilterArray[x];

        // 3. Call your do_work(...) function
        do_work(pd->L, pd->a, pd->R,
                *(pd->graph),           // pass by value if do_work(...) takes Graph graph
                pd->medoid_index,
                pd->filteredMedoids,
                &pointPerFilter);
    }

    return NULL;
}
