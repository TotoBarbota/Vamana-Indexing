#include <raylib.h>
#include <raymath.h>
#include <rlgl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "../headers/dataset.h"
#include "../headers/graph.h"
#include "../headers/threadFunctions.h"

#define WINDOW_WIDTH 1500
#define WINDOW_HEIGHT 900
#define PANEL_WIDTH 350
#define DRAW_POINT_LIMIT 18000
#define PCA_SAMPLE_LIMIT 4096
#define CONNECTION_ROWS 14
#define EXACT_KNN_K 5
#define SEARCH_TRAIL_LIMIT 64
#define SEARCH_TRAIL_DRAW_LIMIT 12
#define FVECS_DIMENSION_LIMIT 256
#define FOCUS_NONE 0
#define FOCUS_SEARCH 1
#define FOCUS_PRUNE 2
#define ROLE_VISITED 1
#define ROLE_FRONTIER 2
#define ROLE_START 3
#define ROLE_QUERY 4
#define ROLE_ACTIVE 5
#define ROLE_REJECTED 6
#define ROLE_WITNESS 7
#define ROLE_PRUNE_CANDIDATE 8

typedef struct {
    int *items;
    int count;
    int capacity;
} EdgeList;

typedef struct {
    Vector3 from;
    Vector3 to;
    Color color;
} RenderLine;

typedef struct {
    DatasetInfo *dataset;
    int point_count;
    Vector3 *positions;
    Vector2 *screen_positions;
    unsigned char *visible;
    int *visible_ids;
    int visible_count;
    unsigned int *degree;
    unsigned int *snapshot_degree;
    EdgeList *outgoing;
    RenderLine *render_lines;
    int render_line_count;
    int render_line_capacity;
    int graph_line_count;
    int graph_snapshot_initialized;
    unsigned long long graph_revision;
    unsigned long long cached_graph_revision;
    int visible_edge_directions;
    int selected_point;
    int connection_offset;
    int current_point;
    int highlight_source;
    int highlight_target;
    int highlight_witness;
    VamanaEventType last_event;
    int *start_points;
    unsigned int *focus_stamps;
    unsigned char *focus_roles;
    unsigned char *snapshot_roles;
    unsigned int focus_generation;
    int focus_mode;
    int focus_enabled;
    int search_expanded_point;
    EdgeList search_neighbors;
    int prune_source;
    int prune_selected;
    EdgeList prune_candidates;
    int active_category;
    int completed_points;
    int points_in_category;
    int finished_categories;
    int category_count;
    int parameter_R;
    int parameter_configured_R;
    int parameter_L;
    int parameter_threads;
    float parameter_alpha;
    unsigned long long events_seen;
    int follow_current;
    int indexing_finished;
    int indexing_failed;
    float pca_explained[3];
    int pca_sample_count;
    int graph_drag_active;
    int graph_drag_moved;
    int category_color_mode;
    int search_visits[SEARCH_TRAIL_LIMIT];
    int search_visit_count;
    int knn_enabled;
    int knn_requested_point;
    int knn_request_pending;
    int knn_busy_point;
    unsigned long long knn_generation;
    unsigned long long knn_busy_generation;
    int knn_shutdown;
    int knn_result_point;
    int knn_result_ready;
    int knn_ids[EXACT_KNN_K];
    int knn_count;
    int knn_projection_overlap;
    pthread_cond_t knn_changed;
    pthread_t knn_thread;
    int knn_thread_started;
    char status[200];
    FILE *trace_file;
    pthread_mutex_t model_mutex;
    pthread_mutex_t control_mutex;
    pthread_cond_t control_changed;
    int paused;
    int restart_requested;
    int step_budget;
    int delay_ms;
} Viewer;

static int append_render_line(Viewer *viewer, Vector3 from, Vector3 to, Color color) {
    if (viewer->render_line_count == viewer->render_line_capacity) {
        int capacity = viewer->render_line_capacity ? viewer->render_line_capacity * 2 : 4096;
        RenderLine *lines = (RenderLine *)realloc(viewer->render_lines,
                                                   (size_t)capacity * sizeof(RenderLine));
        if (!lines) return 0;
        viewer->render_lines = lines;
        viewer->render_line_capacity = capacity;
    }
    viewer->render_lines[viewer->render_line_count++] = (RenderLine){from, to, color};
    return 1;
}

typedef struct {
    Viewer *viewer;
    GraphObserver *observer;
    DatasetInfo *dataset;
    int L;
    int R_small;
    float alpha;
    int threads;
    FILE *results;
    pthread_t thread;
    Graph *graphs;
    int graph_count;
    int started;
    int finished;
} IndexTask;

static int parse_int(const char *value, int *out) {
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    if (!value[0] || !end || *end || parsed < 1 || parsed > 2147483647L) return 0;
    *out = (int)parsed;
    return 1;
}

static int reserve_edges(EdgeList *list, int needed) {
    if (needed <= list->capacity) return 1;
    int capacity = list->capacity ? list->capacity : 4;
    while (capacity < needed) capacity *= 2;
    int *items = (int *)realloc(list->items, (size_t)capacity * sizeof(int));
    if (!items) return 0;
    list->items = items;
    list->capacity = capacity;
    return 1;
}

static void clear_edges(EdgeList *list) {
    list->count = 0;
}

static int add_visual_edge(EdgeList *list, int target) {
    for (int i = 0; i < list->count; i++) {
        if (list->items[i] == target) return 0;
    }
    if (reserve_edges(list, list->count + 1)) {
        list->items[list->count++] = target;
        return 1;
    }
    return 0;
}

static void remove_visual_edge(EdgeList *list, int target) {
    for (int i = 0; i < list->count; i++) {
        if (list->items[i] != target) continue;
        memmove(&list->items[i], &list->items[i + 1],
                (size_t)(list->count - i - 1) * sizeof(int));
        list->count--;
        return;
    }
}

static int filter_slot_for_category(const Viewer *viewer, int category) {
    for (int i = 0; i < viewer->dataset->filterInfo.num_filters; i++) {
        if (viewer->dataset->filterInfo.filtersPoints[i].filter_index == category) return i;
    }
    return -1;
}

static int active_start_point(const Viewer *viewer) {
    int slot = filter_slot_for_category(viewer, viewer->active_category);
    return slot >= 0 && viewer->start_points ? viewer->start_points[slot] : -1;
}

static void advance_focus_generation(Viewer *viewer) {
    viewer->focus_generation++;
    if (viewer->focus_generation == 0) {
        if (viewer->focus_stamps) {
            memset(viewer->focus_stamps, 0,
                   (size_t)viewer->point_count * sizeof(*viewer->focus_stamps));
        }
        viewer->focus_generation = 1;
    }
}

static void mark_focus_role(Viewer *viewer, int point, unsigned char role) {
    if (point < 0 || point >= viewer->point_count || !viewer->focus_stamps) return;
    viewer->focus_stamps[point] = viewer->focus_generation;
    viewer->focus_roles[point] = role;
}

static void rebuild_search_focus(Viewer *viewer) {
    advance_focus_generation(viewer);
    mark_focus_role(viewer, active_start_point(viewer), ROLE_START);
    mark_focus_role(viewer, viewer->current_point, ROLE_QUERY);
    for (int i = 0; i < viewer->search_visit_count; i++)
        mark_focus_role(viewer, viewer->search_visits[i], ROLE_VISITED);
    mark_focus_role(viewer, viewer->search_expanded_point, ROLE_ACTIVE);
    for (int i = 0; i < viewer->search_neighbors.count; i++)
        mark_focus_role(viewer, viewer->search_neighbors.items[i], ROLE_FRONTIER);
}

static void rebuild_prune_focus(Viewer *viewer) {
    advance_focus_generation(viewer);
    mark_focus_role(viewer, active_start_point(viewer), ROLE_START);
    mark_focus_role(viewer, viewer->current_point, ROLE_QUERY);
    mark_focus_role(viewer, viewer->prune_source, ROLE_ACTIVE);
    for (int i = 0; i < viewer->prune_candidates.count; i++)
        mark_focus_role(viewer, viewer->prune_candidates.items[i], ROLE_PRUNE_CANDIDATE);
    mark_focus_role(viewer, viewer->prune_selected, ROLE_ACTIVE);
    if (viewer->last_event == VAMANA_EVENT_CANDIDATE_PRUNED) {
        mark_focus_role(viewer, viewer->highlight_target, ROLE_REJECTED);
        mark_focus_role(viewer, viewer->highlight_witness, ROLE_WITNESS);
    }
}

static void clear_step_focus(Viewer *viewer) {
    advance_focus_generation(viewer);
    viewer->focus_mode = FOCUS_NONE;
    viewer->search_expanded_point = -1;
    viewer->search_neighbors.count = 0;
    viewer->prune_source = -1;
    viewer->prune_selected = -1;
    viewer->prune_candidates.count = 0;
}

static void capture_expansion_neighbors(Viewer *viewer, const Graph *graph,
                                        int expanded_position) {
    clear_edges(&viewer->search_neighbors);
    if (!graph || expanded_position < 0 || expanded_position >= graph->num_points) return;
    const Point *expanded = &graph->points[expanded_position];
    for (int i = 0; i < expanded->edge_count; i++) {
        int local_neighbor = expanded->edges[i];
        if (local_neighbor >= 0 && local_neighbor < graph->num_points)
            (void)add_visual_edge(&viewer->search_neighbors,
                                  graph->points[local_neighbor].index);
    }
}

static int visible_outgoing_count(const Viewer *viewer, int source, const EdgeList *list) {
    if (source < 0 || source >= viewer->point_count || !viewer->visible[source]) return 0;
    int count = 0;
    for (int i = 0; i < list->count; i++) {
        int target = list->items[i];
        if (target >= 0 && target < viewer->point_count && viewer->visible[target]) count++;
    }
    return count;
}

static int should_track(const Viewer *viewer, int point) {
    return point >= 0 && point < viewer->point_count &&
           (viewer->visible[point] || point == viewer->selected_point ||
            point == viewer->current_point);
}

static void capture_graph_point(Viewer *viewer, const Graph *graph, int local_index) {
    if (!graph || local_index < 0 || local_index >= graph->num_points) return;
    const Point *point = &graph->points[local_index];
    int id = point->index;
    if (id < 0 || id >= viewer->point_count) return;
    viewer->degree[id] = point->edge_count > 0 ? (unsigned int)point->edge_count : 0;
    viewer->graph_revision++;
    if (!should_track(viewer, id)) return;
    EdgeList *edges = &viewer->outgoing[id];
    viewer->visible_edge_directions -= visible_outgoing_count(viewer, id, edges);
    clear_edges(edges);
    if (!reserve_edges(edges, point->edge_count)) return;
    for (int i = 0; i < point->edge_count; i++) {
        int local_target = point->edges[i];
        if (local_target >= 0 && local_target < graph->num_points) {
            edges->items[edges->count++] = graph->points[local_target].index;
        }
    }
    viewer->visible_edge_directions += visible_outgoing_count(viewer, id, edges);
}

static const char *event_name(VamanaEventType type) {
    switch (type) {
        case VAMANA_EVENT_GRAPH_READY: return "graph_ready";
        case VAMANA_EVENT_START_POINT: return "start_point";
        case VAMANA_EVENT_POINT_START: return "point_start";
        case VAMANA_EVENT_SEARCH_VISIT: return "search_visit";
        case VAMANA_EVENT_PRUNE_START: return "prune_start";
        case VAMANA_EVENT_EDGE_CLEAR: return "edge_clear";
        case VAMANA_EVENT_PRUNE_SELECT: return "prune_select";
        case VAMANA_EVENT_CANDIDATE_PRUNED: return "candidate_pruned";
        case VAMANA_EVENT_EDGE_ADD: return "edge_add";
        case VAMANA_EVENT_POINT_DONE: return "point_done";
        case VAMANA_EVENT_INDEX_DONE: return "index_done";
        default: return "unknown";
    }
}

static int event_is_checkpoint(VamanaEventType type) {
    return type == VAMANA_EVENT_POINT_START ||
           type == VAMANA_EVENT_START_POINT ||
           type == VAMANA_EVENT_SEARCH_VISIT ||
           type == VAMANA_EVENT_PRUNE_START ||
           type == VAMANA_EVENT_PRUNE_SELECT ||
           type == VAMANA_EVENT_CANDIDATE_PRUNED ||
           type == VAMANA_EVENT_EDGE_ADD ||
           type == VAMANA_EVENT_POINT_DONE ||
           type == VAMANA_EVENT_INDEX_DONE;
}

static void write_trace(Viewer *viewer, const VamanaEvent *event) {
    if (!viewer->trace_file) return;
    fprintf(viewer->trace_file, "%s,%d,%d,%d,%d,%d,%d,%d,%d\n",
            event_name(event->type), event->filter_category, event->completed_points,
            event->total_points, event->source_index, event->target_index,
            event->witness_index, event->candidate_count, event->selected_count);
    if (event->type == VAMANA_EVENT_POINT_START ||
        event->type == VAMANA_EVENT_PRUNE_START ||
        event->type == VAMANA_EVENT_POINT_DONE ||
        event->type == VAMANA_EVENT_INDEX_DONE) {
        fflush(viewer->trace_file);
    }
}

static void apply_event(void *context, const Graph *graph, const VamanaEvent *event) {
    Viewer *viewer = (Viewer *)context;
    pthread_mutex_lock(&viewer->model_mutex);
    viewer->events_seen++;
    viewer->last_event = event->type;
    viewer->highlight_witness = event->witness_index;
    viewer->active_category = event->filter_category;
    viewer->completed_points = event->completed_points;
    viewer->points_in_category = event->total_points;
    write_trace(viewer, event);

    switch (event->type) {
        case VAMANA_EVENT_GRAPH_READY:
            for (int i = 0; graph && i < graph->num_points; i++) {
                capture_graph_point(viewer, graph, i);
            }
            clear_step_focus(viewer);
            snprintf(viewer->status, sizeof(viewer->status),
                     "Initial random graph for category %d", event->filter_category);
            break;
        case VAMANA_EVENT_START_POINT: {
            int slot = filter_slot_for_category(viewer, event->filter_category);
            if (slot >= 0 && viewer->start_points)
                viewer->start_points[slot] = event->source_index;
            snprintf(viewer->status, sizeof(viewer->status),
                     "Greedy search start | point #%d", event->source_index);
            break;
        }
        case VAMANA_EVENT_POINT_START:
            viewer->current_point = event->source_index;
            viewer->search_visit_count = 0;
            viewer->search_expanded_point = -1;
            viewer->search_neighbors.count = 0;
            viewer->focus_mode = FOCUS_SEARCH;
            if (viewer->follow_current) {
                viewer->selected_point = event->source_index;
                viewer->connection_offset = 0;
            }
            capture_graph_point(viewer, graph, event->source_position);
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = -1;
            snprintf(viewer->status, sizeof(viewer->status),
                     "Search #%d from #%d", event->source_index,
                     active_start_point(viewer));
            rebuild_search_focus(viewer);
            break;
        case VAMANA_EVENT_SEARCH_VISIT:
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = event->target_index;
            viewer->search_expanded_point = event->target_index;
            if (event->target_index >= 0 && event->target_index < viewer->point_count) {
                if (viewer->search_visit_count == SEARCH_TRAIL_LIMIT) {
                    memmove(viewer->search_visits, viewer->search_visits + 1,
                            (SEARCH_TRAIL_LIMIT - 1) * sizeof(int));
                    viewer->search_visit_count--;
                }
                viewer->search_visits[viewer->search_visit_count++] = event->target_index;
            }
            capture_expansion_neighbors(viewer, graph, event->target_position);
            snprintf(viewer->status, sizeof(viewer->status),
                     "Search target #%d | expand #%d | visited %d | frontier %d",
                     event->source_index, event->target_index,
                     event->selected_count, event->candidate_count);
            rebuild_search_focus(viewer);
            break;
        case VAMANA_EVENT_PRUNE_START:
            if (viewer->follow_current) {
                viewer->selected_point = event->source_index;
                viewer->connection_offset = 0;
            }
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = -1;
            viewer->focus_mode = FOCUS_PRUNE;
            viewer->prune_source = event->source_index;
            viewer->prune_selected = -1;
            clear_edges(&viewer->prune_candidates);
            for (int i = 0; graph && event->candidate_positions &&
                            i < event->candidate_position_count; i++) {
                int local_candidate = event->candidate_positions[i];
                if (local_candidate >= 0 && local_candidate < graph->num_points)
                    (void)add_visual_edge(&viewer->prune_candidates,
                                          graph->points[local_candidate].index);
            }
            capture_graph_point(viewer, graph, event->source_position);
            snprintf(viewer->status, sizeof(viewer->status),
                     "Prune #%d | %d candidates | max %d links",
                     event->source_index, event->candidate_count, viewer->parameter_R);
            rebuild_prune_focus(viewer);
            break;
        case VAMANA_EVENT_EDGE_CLEAR:
            if (event->source_index >= 0 && event->source_index < viewer->point_count) {
                viewer->degree[event->source_index] = 0;
                viewer->graph_revision++;
                viewer->visible_edge_directions -= visible_outgoing_count(
                    viewer, event->source_index, &viewer->outgoing[event->source_index]);
                clear_edges(&viewer->outgoing[event->source_index]);
            }
            if (viewer->focus_mode == FOCUS_PRUNE) rebuild_prune_focus(viewer);
            break;
        case VAMANA_EVENT_PRUNE_SELECT:
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = event->target_index;
            viewer->prune_selected = event->target_index;
            snprintf(viewer->status, sizeof(viewer->status),
                     "Prune #%d: pick #%d | alpha %.2f",
                     event->source_index, event->target_index, viewer->parameter_alpha);
            rebuild_prune_focus(viewer);
            break;
        case VAMANA_EVENT_CANDIDATE_PRUNED:
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = event->target_index;
            viewer->prune_selected = event->witness_index;
            remove_visual_edge(&viewer->prune_candidates, event->target_index);
            snprintf(viewer->status, sizeof(viewer->status),
                     "Reject #%d | alpha-covered by witness #%d",
                     event->target_index, event->witness_index);
            rebuild_prune_focus(viewer);
            break;
        case VAMANA_EVENT_EDGE_ADD:
            if (event->source_index >= 0 && event->source_index < viewer->point_count) {
                viewer->degree[event->source_index]++;
                viewer->graph_revision++;
                if (should_track(viewer, event->source_index)) {
                    int added = add_visual_edge(&viewer->outgoing[event->source_index],
                                                event->target_index);
                    if (added && viewer->visible[event->source_index] &&
                        event->target_index >= 0 && event->target_index < viewer->point_count &&
                        viewer->visible[event->target_index]) {
                        viewer->visible_edge_directions++;
                    }
                }
            }
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = event->target_index;
            if (viewer->focus_mode == FOCUS_PRUNE &&
                event->source_index == viewer->prune_source) {
                remove_visual_edge(&viewer->prune_candidates, event->target_index);
                viewer->prune_selected = event->target_index;
                rebuild_prune_focus(viewer);
            } else if (viewer->focus_mode == FOCUS_PRUNE) {
                rebuild_prune_focus(viewer);
                mark_focus_role(viewer, event->source_index, ROLE_ACTIVE);
                mark_focus_role(viewer, event->target_index, ROLE_ACTIVE);
            }
            snprintf(viewer->status, sizeof(viewer->status),
                     "Kept edge #%d -> #%d", event->source_index, event->target_index);
            break;
        case VAMANA_EVENT_POINT_DONE:
            viewer->completed_points = event->completed_points;
            viewer->highlight_source = event->source_index;
            viewer->highlight_target = -1;
            viewer->focus_mode = FOCUS_SEARCH;
            viewer->search_expanded_point = event->source_index;
            capture_expansion_neighbors(viewer, graph, event->source_position);
            rebuild_search_focus(viewer);
            snprintf(viewer->status, sizeof(viewer->status),
                     "Point %d complete | %d / %d in this category",
                     event->source_index, event->completed_points, event->total_points);
            break;
        case VAMANA_EVENT_INDEX_DONE:
            clear_step_focus(viewer);
            viewer->finished_categories++;
            viewer->completed_points = event->total_points;
            snprintf(viewer->status, sizeof(viewer->status),
                     "Category %d finished | %d / %d categories",
                     event->filter_category, viewer->finished_categories,
                     viewer->category_count);
            if (viewer->finished_categories >= viewer->category_count) {
                viewer->indexing_finished = 1;
                snprintf(viewer->status, sizeof(viewer->status),
                         "Indexing complete | all %d categories", viewer->category_count);
            }
            break;
    }
    pthread_mutex_unlock(&viewer->model_mutex);

    if (event_is_checkpoint(event->type)) {
        pthread_mutex_lock(&viewer->control_mutex);
        while (viewer->paused && viewer->step_budget == 0 && !viewer->restart_requested) {
            pthread_cond_wait(&viewer->control_changed, &viewer->control_mutex);
        }
        if (viewer->restart_requested) {
            pthread_mutex_unlock(&viewer->control_mutex);
            return;
        }
        if (viewer->paused && viewer->step_budget > 0) {
            viewer->step_budget--;
            pthread_mutex_unlock(&viewer->control_mutex);
            return;
        }
        if (viewer->delay_ms > 0) {
            struct timespec deadline;
            clock_gettime(CLOCK_REALTIME, &deadline);
            deadline.tv_nsec += (long)viewer->delay_ms * 1000000L;
            deadline.tv_sec += deadline.tv_nsec / 1000000000L;
            deadline.tv_nsec %= 1000000000L;
            (void)pthread_cond_timedwait(&viewer->control_changed,
                                         &viewer->control_mutex, &deadline);
        }
        while (viewer->paused && viewer->step_budget == 0 && !viewer->restart_requested) {
            pthread_cond_wait(&viewer->control_changed, &viewer->control_mutex);
        }
        if (viewer->restart_requested) {
            pthread_mutex_unlock(&viewer->control_mutex);
            return;
        }
        if (viewer->paused && viewer->step_budget > 0) viewer->step_budget--;
        pthread_mutex_unlock(&viewer->control_mutex);
    }
}

static int viewer_should_cancel(void *context) {
    Viewer *viewer = (Viewer *)context;
    pthread_mutex_lock(&viewer->control_mutex);
    int cancel = viewer->restart_requested;
    pthread_mutex_unlock(&viewer->control_mutex);
    return cancel;
}

static void request_index_restart(Viewer *viewer) {
    pthread_mutex_lock(&viewer->control_mutex);
    viewer->restart_requested = 1;
    viewer->paused = 0;
    viewer->step_budget = 0;
    pthread_cond_broadcast(&viewer->control_changed);
    pthread_mutex_unlock(&viewer->control_mutex);

    pthread_mutex_lock(&viewer->model_mutex);
    viewer->knn_generation++;
    viewer->knn_request_pending = 0;
    viewer->knn_requested_point = -1;
    viewer->knn_result_ready = 0;
    viewer->knn_result_point = -1;
    viewer->knn_count = 0;
    snprintf(viewer->status, sizeof(viewer->status), "Restarting | stopping current index run");
    if (viewer->trace_file) {
        fprintf(viewer->trace_file, "restart,-1,0,%d,-1,-1,-1,0,0\n", viewer->point_count);
        fflush(viewer->trace_file);
    }
    pthread_cond_broadcast(&viewer->knn_changed);
    pthread_mutex_unlock(&viewer->model_mutex);
}

static int index_task_finished(Viewer *viewer, IndexTask *task) {
    pthread_mutex_lock(&viewer->model_mutex);
    int finished = task->finished;
    pthread_mutex_unlock(&viewer->model_mutex);
    return finished;
}

static void discard_task_graphs(IndexTask *task) {
    if (task->graphs) {
        for (int i = 0; i < task->graph_count; i++) free_graph(task->graphs[i]);
        free(task->graphs);
    }
    task->graphs = NULL;
    task->graph_count = 0;
    task->started = 0;
    task->finished = 0;
}

static void reset_viewer_run(Viewer *viewer) {
    pthread_mutex_lock(&viewer->model_mutex);
    for (int i = 0; i < viewer->point_count; i++) {
        viewer->degree[i] = 0;
        viewer->snapshot_degree[i] = 0;
        clear_edges(&viewer->outgoing[i]);
    }
    viewer->visible_edge_directions = 0;
    viewer->render_line_count = 0;
    viewer->graph_line_count = 0;
    viewer->graph_snapshot_initialized = 0;
    viewer->graph_revision++;
    viewer->cached_graph_revision = 0;
    viewer->selected_point = viewer->visible_count > 0 ? viewer->visible_ids[0] : -1;
    viewer->connection_offset = 0;
    viewer->current_point = -1;
    viewer->highlight_source = -1;
    viewer->highlight_target = -1;
    viewer->highlight_witness = -1;
    viewer->last_event = VAMANA_EVENT_GRAPH_READY;
    viewer->active_category = -1;
    viewer->completed_points = 0;
    viewer->points_in_category = viewer->point_count;
    viewer->finished_categories = 0;
    viewer->events_seen = 0;
    viewer->indexing_finished = 0;
    viewer->indexing_failed = 0;
    viewer->follow_current = 1;
    viewer->search_visit_count = 0;
    if (viewer->start_points) {
        for (int i = 0; i < viewer->category_count; i++) viewer->start_points[i] = -1;
    }
    clear_edges(&viewer->search_neighbors);
    clear_edges(&viewer->prune_candidates);
    viewer->search_expanded_point = -1;
    viewer->prune_source = -1;
    viewer->prune_selected = -1;
    viewer->focus_mode = FOCUS_NONE;
    advance_focus_generation(viewer);
    viewer->knn_generation++;
    viewer->knn_request_pending = 0;
    viewer->knn_requested_point = -1;
    viewer->knn_busy_point = -1;
    viewer->knn_result_point = -1;
    viewer->knn_result_ready = 0;
    viewer->knn_count = 0;
    viewer->knn_projection_overlap = 0;
    for (int i = 0; i < EXACT_KNN_K; i++) viewer->knn_ids[i] = -1;
    snprintf(viewer->status, sizeof(viewer->status), "Restarted | preparing Vamana indexing");
    pthread_cond_broadcast(&viewer->knn_changed);
    pthread_mutex_unlock(&viewer->model_mutex);

    pthread_mutex_lock(&viewer->control_mutex);
    viewer->restart_requested = 0;
    viewer->paused = 0;
    viewer->step_budget = 0;
    pthread_cond_broadcast(&viewer->control_changed);
    pthread_mutex_unlock(&viewer->control_mutex);
}

static void *index_worker(void *argument) {
    IndexTask *task = (IndexTask *)argument;
    task->graphs = threadStitchedVamanaIndexing_observed(
        task->dataset, task->L, task->alpha, task->R_small, task->threads,
        task->results, task->observer);
    task->graph_count = task->dataset->filterInfo.num_filters;
    int cancelled = viewer_should_cancel(task->viewer);
    pthread_mutex_lock(&task->viewer->model_mutex);
    if (!task->graphs && !cancelled) {
        task->viewer->indexing_failed = 1;
        snprintf(task->viewer->status, sizeof(task->viewer->status),
                 "Indexing failed | check the terminal output");
    }
    task->finished = 1;
    pthread_mutex_unlock(&task->viewer->model_mutex);
    return NULL;
}

static int build_projection(Viewer *viewer) {
    int count = viewer->point_count;
    int dimensions = viewer->dataset->num_dimensions > 0
        ? viewer->dataset->num_dimensions : 100;
    viewer->positions = (Vector3 *)calloc((size_t)count, sizeof(Vector3));
    viewer->screen_positions = (Vector2 *)calloc((size_t)count, sizeof(Vector2));
    viewer->visible = (unsigned char *)calloc((size_t)count, sizeof(unsigned char));
    viewer->visible_ids = (int *)malloc((size_t)count * sizeof(int));
    viewer->degree = (unsigned int *)calloc((size_t)count, sizeof(unsigned int));
    viewer->snapshot_degree = (unsigned int *)calloc((size_t)count, sizeof(unsigned int));
    viewer->outgoing = (EdgeList *)calloc((size_t)count, sizeof(EdgeList));
    viewer->focus_stamps = (unsigned int *)calloc((size_t)count, sizeof(unsigned int));
    viewer->focus_roles = (unsigned char *)calloc((size_t)count, sizeof(unsigned char));
    viewer->snapshot_roles = (unsigned char *)calloc((size_t)count, sizeof(unsigned char));
    viewer->start_points = (int *)malloc((size_t)viewer->category_count * sizeof(int));
    if (viewer->start_points) {
        for (int i = 0; i < viewer->category_count; i++) viewer->start_points[i] = -1;
    }
    viewer->focus_generation = 1;
    viewer->search_expanded_point = -1;
    viewer->prune_source = -1;
    viewer->prune_selected = -1;
    if (!viewer->positions || !viewer->screen_positions || !viewer->visible ||
        !viewer->visible_ids || !viewer->degree || !viewer->snapshot_degree ||
        !viewer->outgoing || !viewer->focus_stamps || !viewer->focus_roles ||
        !viewer->snapshot_roles || !viewer->start_points) return 0;

    /* PCA gives the 3D view the directions of greatest data variance.
       Evenly spaced rows keep this bounded for large datasets; small runs use
       every point, so their covariance and projection are exact. */
    int sample_count = count < PCA_SAMPLE_LIMIT ? count : PCA_SAMPLE_LIMIT;
    if (sample_count < 1) return 0;
    viewer->pca_sample_count = sample_count;
    double *mean = (double *)calloc((size_t)dimensions, sizeof(double));
    double *covariance = (double *)calloc((size_t)dimensions * dimensions, sizeof(double));
    double *eigenvectors = (double *)calloc((size_t)dimensions * dimensions, sizeof(double));
    double *eigenvalues = (double *)calloc((size_t)dimensions, sizeof(double));
    int *sorted_indices = (int *)malloc((size_t)dimensions * sizeof(int));
    if (!mean || !covariance || !eigenvectors || !eigenvalues || !sorted_indices) {
        free(mean);
        free(covariance);
        free(eigenvectors);
        free(eigenvalues);
        free(sorted_indices);
        return 0;
    }

    for (int s = 0; s < sample_count; s++) {
        int point_index = (int)(((long long)s * count) / sample_count);
        const float *vector = viewer->dataset->datapoints[point_index].vectors;
        if (!vector) continue;
        for (int d = 0; d < dimensions; d++) {
            if (isfinite(vector[d])) mean[d] += vector[d];
        }
    }
    for (int d = 0; d < dimensions; d++) mean[d] /= (double)sample_count;

    for (int s = 0; s < sample_count; s++) {
        int point_index = (int)(((long long)s * count) / sample_count);
        const float *vector = viewer->dataset->datapoints[point_index].vectors;
        if (!vector) continue;
        for (int row = 0; row < dimensions; row++) {
            double a = isfinite(vector[row]) ? (double)vector[row] - mean[row] : 0.0;
            for (int column = row; column < dimensions; column++) {
                double b = isfinite(vector[column]) ? (double)vector[column] - mean[column] : 0.0;
                covariance[(size_t)row * dimensions + column] += a * b;
            }
        }
    }
    for (int row = 0; row < dimensions; row++) {
        for (int column = row; column < dimensions; column++) {
            double value = covariance[(size_t)row * dimensions + column] /
                           (double)(sample_count > 1 ? sample_count - 1 : 1);
            covariance[(size_t)row * dimensions + column] = value;
            covariance[(size_t)column * dimensions + row] = value;
        }
        eigenvectors[(size_t)row * dimensions + row] = 1.0;
    }

    /* Symmetric Jacobi eigensolver; this avoids an extra numerical-library
       dependency while handling the supported vector dimensions. */
    for (int sweep = 0; sweep < 48; sweep++) {
        double largest_off_diagonal = 0.0;
        for (int p = 0; p < dimensions - 1; p++) {
            for (int q = p + 1; q < dimensions; q++) {
                double apq = covariance[(size_t)p * dimensions + q];
                double magnitude = fabs(apq);
                if (magnitude > largest_off_diagonal) largest_off_diagonal = magnitude;
                if (magnitude < 1e-12) continue;

                double app = covariance[(size_t)p * dimensions + p];
                double aqq = covariance[(size_t)q * dimensions + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = copysign(1.0 / (fabs(tau) + sqrt(1.0 + tau * tau)), tau);
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                covariance[(size_t)p * dimensions + p] = app - t * apq;
                covariance[(size_t)q * dimensions + q] = aqq + t * apq;
                covariance[(size_t)p * dimensions + q] = 0.0;
                covariance[(size_t)q * dimensions + p] = 0.0;
                for (int k = 0; k < dimensions; k++) {
                    if (k != p && k != q) {
                        double akp = covariance[(size_t)k * dimensions + p];
                        double akq = covariance[(size_t)k * dimensions + q];
                        double next_kp = c * akp - s * akq;
                        double next_kq = s * akp + c * akq;
                        covariance[(size_t)k * dimensions + p] = next_kp;
                        covariance[(size_t)p * dimensions + k] = next_kp;
                        covariance[(size_t)k * dimensions + q] = next_kq;
                        covariance[(size_t)q * dimensions + k] = next_kq;
                    }
                    double vkp = eigenvectors[(size_t)k * dimensions + p];
                    double vkq = eigenvectors[(size_t)k * dimensions + q];
                    eigenvectors[(size_t)k * dimensions + p] = c * vkp - s * vkq;
                    eigenvectors[(size_t)k * dimensions + q] = s * vkp + c * vkq;
                }
            }
        }
        if (largest_off_diagonal < 1e-10) break;
    }
    for (int d = 0; d < dimensions; d++)
        eigenvalues[d] = covariance[(size_t)d * dimensions + d];

    for (int d = 0; d < dimensions; d++) sorted_indices[d] = d;
    for (int i = 0; i < 3; i++) {
        int best = i;
        for (int j = i + 1; j < dimensions; j++)
            if (eigenvalues[sorted_indices[j]] > eigenvalues[sorted_indices[best]]) best = j;
        int swap = sorted_indices[i]; sorted_indices[i] = sorted_indices[best]; sorted_indices[best] = swap;
    }
    double total_variance = 0.0;
    for (int d = 0; d < dimensions; d++)
        if (eigenvalues[d] > 0.0) total_variance += eigenvalues[d];
    for (int axis = 0; axis < 3; axis++) {
        double component_variance = axis < dimensions
            ? eigenvalues[sorted_indices[axis]] : 0.0;
        viewer->pca_explained[axis] = total_variance > 0.0
            ? (float)(100.0 * component_variance / total_variance) : 0.0f;
    }

    double max_abs = 0.0;
    for (int i = 0; i < count; i++) {
        const float *vector = viewer->dataset->datapoints[i].vectors;
        double projected[3] = {0.0, 0.0, 0.0};
        if (vector) {
            for (int axis = 0; axis < 3; axis++) {
                int component = axis < dimensions ? sorted_indices[axis] : -1;
                if (component < 0) continue;
                for (int d = 0; d < dimensions; d++) {
                    double value = isfinite(vector[d]) ? (double)vector[d] - mean[d] : 0.0;
                    projected[axis] += value * eigenvectors[(size_t)d * dimensions + component];
                }
            }
        }
        viewer->positions[i] = (Vector3){(float)projected[0],
                                         (float)projected[1],
                                         (float)projected[2]};
        for (int axis = 0; axis < 3; axis++)
            if (fabs(projected[axis]) > max_abs) max_abs = fabs(projected[axis]);
    }
    const float scale = max_abs > 1e-9 ? (float)(18.0 / max_abs) : 1.0f;
    for (int i = 0; i < count; i++) {
        viewer->positions[i].x *= scale;
        viewer->positions[i].y *= scale;
        viewer->positions[i].z *= scale;
    }
    free(covariance);
    free(eigenvectors);
    free(mean);
    free(eigenvalues);
    free(sorted_indices);

    int stride = (count + DRAW_POINT_LIMIT - 1) / DRAW_POINT_LIMIT;
    if (stride < 1) stride = 1;
    for (int i = 0; i < count; i += stride) viewer->visible[i] = 1;
    if (count > 0) viewer->visible[0] = 1;
    for (int i = 0; i < count; i++) {
        if (viewer->visible[i]) viewer->visible_ids[viewer->visible_count++] = i;
    }
    viewer->selected_point = count > 0 ? viewer->visible_ids[0] : -1;
    viewer->current_point = -1;
    viewer->highlight_source = -1;
    viewer->highlight_target = -1;
    viewer->follow_current = 1;
    snprintf(viewer->status, sizeof(viewer->status), "Preparing stitched Vamana indexing");
    return 1;
}

static Color heat_color(float value) {
    if (value < 0.0f) value = 0.0f;
    if (value > 1.0f) value = 1.0f;
    const Color stops[] = {
        {32, 88, 190, 255}, {31, 190, 220, 255}, {109, 218, 122, 255},
        {255, 205, 65, 255}, {235, 72, 74, 255}
    };
    float scaled = value * 4.0f;
    int index = (int)scaled;
    if (index > 3) index = 3;
    float blend = scaled - (float)index;
    Color a = stops[index];
    Color b = stops[index + 1];
    return (Color){(unsigned char)(a.r + (b.r - a.r) * blend),
                   (unsigned char)(a.g + (b.g - a.g) * blend),
                   (unsigned char)(a.b + (b.b - a.b) * blend), 255};
}

static Color blend_color(Color from, Color to, float amount) {
    if (amount < 0.0f) amount = 0.0f;
    if (amount > 1.0f) amount = 1.0f;
    return (Color){
        (unsigned char)(from.r + (to.r - from.r) * amount),
        (unsigned char)(from.g + (to.g - from.g) * amount),
        (unsigned char)(from.b + (to.b - from.b) * amount),
        255
    };
}

static Color category_color(int category) {
    static const Color palette[] = {
        {75, 164, 247, 255}, {247, 111, 96, 255}, {72, 208, 168, 255},
        {255, 181, 73, 255}, {184, 133, 255, 255}, {61, 205, 218, 255},
        {255, 125, 190, 255}, {207, 220, 104, 255}
    };
    unsigned int hash = (unsigned int)category * 2654435761u;
    return palette[hash % (sizeof(palette) / sizeof(palette[0]))];
}

static void insert_nearest(int ids[EXACT_KNN_K], double distances[EXACT_KNN_K],
                           int candidate, double distance) {
    int at = EXACT_KNN_K;
    while (at > 0 && distance < distances[at - 1]) at--;
    if (at == EXACT_KNN_K) return;
    for (int i = EXACT_KNN_K - 1; i > at; i--) {
        ids[i] = ids[i - 1];
        distances[i] = distances[i - 1];
    }
    ids[at] = candidate;
    distances[at] = distance;
}

static void *exact_knn_worker(void *argument) {
    Viewer *viewer = (Viewer *)argument;
    for (;;) {
        pthread_mutex_lock(&viewer->model_mutex);
        while (!viewer->knn_request_pending && !viewer->knn_shutdown)
            pthread_cond_wait(&viewer->knn_changed, &viewer->model_mutex);
        if (viewer->knn_shutdown) {
            pthread_mutex_unlock(&viewer->model_mutex);
            return NULL;
        }
        int query = viewer->knn_requested_point;
        unsigned long long generation = viewer->knn_generation;
        viewer->knn_request_pending = 0;
        viewer->knn_busy_point = query;
        viewer->knn_busy_generation = generation;
        pthread_mutex_unlock(&viewer->model_mutex);

        int exact_ids[EXACT_KNN_K];
        int projected_ids[EXACT_KNN_K];
        double exact_distances[EXACT_KNN_K];
        double projected_distances[EXACT_KNN_K];
        for (int i = 0; i < EXACT_KNN_K; i++) {
            exact_ids[i] = -1;
            projected_ids[i] = -1;
            exact_distances[i] = HUGE_VAL;
            projected_distances[i] = HUGE_VAL;
        }
        int exact_count = 0;
        int projected_count = 0;
        int cancelled = 0;
        int query_category = viewer->dataset->datapoints[query].category;
        const float *query_vector = viewer->dataset->datapoints[query].vectors;
        for (int candidate = 0; candidate < viewer->point_count; candidate++) {
            if ((candidate & 255) == 0) {
                pthread_mutex_lock(&viewer->model_mutex);
                cancelled = viewer->knn_shutdown || viewer->knn_generation != generation;
                pthread_mutex_unlock(&viewer->model_mutex);
                if (cancelled) break;
            }
            if (candidate == query ||
                viewer->dataset->datapoints[candidate].category != query_category ||
                !query_vector || !viewer->dataset->datapoints[candidate].vectors) continue;

            const float *candidate_vector = viewer->dataset->datapoints[candidate].vectors;
            double high_dimensional_distance = 0.0;
            int valid = 1;
            for (int d = 0; d < viewer->dataset->num_dimensions; d++) {
                if (!isfinite(query_vector[d]) || !isfinite(candidate_vector[d])) {
                    valid = 0;
                    break;
                }
                double delta = (double)query_vector[d] - candidate_vector[d];
                high_dimensional_distance += delta * delta;
            }
            if (!valid) continue;
            Vector3 a = viewer->positions[query];
            Vector3 b = viewer->positions[candidate];
            double dx = (double)a.x - b.x;
            double dy = (double)a.y - b.y;
            double dz = (double)a.z - b.z;
            insert_nearest(exact_ids, exact_distances, candidate, high_dimensional_distance);
            insert_nearest(projected_ids, projected_distances, candidate,
                           dx * dx + dy * dy + dz * dz);
            if (exact_count < EXACT_KNN_K) exact_count++;
            if (projected_count < EXACT_KNN_K) projected_count++;
        }

        pthread_mutex_lock(&viewer->model_mutex);
        if (!cancelled && !viewer->knn_shutdown && viewer->knn_generation == generation) {
            viewer->knn_result_point = query;
            viewer->knn_count = exact_count;
            viewer->knn_projection_overlap = 0;
            for (int i = 0; i < exact_count; i++) {
                viewer->knn_ids[i] = exact_ids[i];
                for (int j = 0; j < projected_count; j++) {
                    if (exact_ids[i] == projected_ids[j]) {
                        viewer->knn_projection_overlap++;
                        break;
                    }
                }
            }
            viewer->knn_result_ready = 1;
        }
        if (viewer->knn_busy_generation == generation) viewer->knn_busy_point = -1;
        pthread_mutex_unlock(&viewer->model_mutex);
    }
}

static void request_exact_knn(Viewer *viewer) {
    pthread_mutex_lock(&viewer->model_mutex);
    if (!viewer->knn_thread_started) {
        pthread_mutex_unlock(&viewer->model_mutex);
        return;
    }
    int selected = viewer->selected_point;
    int can_compute = selected >= 0 && selected < viewer->point_count &&
                      (!viewer->follow_current || viewer->indexing_finished);
    if (!can_compute) {
        if (viewer->knn_request_pending) {
            viewer->knn_generation++;
            viewer->knn_request_pending = 0;
            viewer->knn_requested_point = -1;
        }
    } else if ((!viewer->knn_result_ready || viewer->knn_result_point != selected) &&
               !(viewer->knn_request_pending && viewer->knn_requested_point == selected) &&
               !(viewer->knn_busy_point == selected &&
                 viewer->knn_busy_generation == viewer->knn_generation)) {
        viewer->knn_generation++;
        viewer->knn_requested_point = selected;
        viewer->knn_request_pending = 1;
        pthread_cond_signal(&viewer->knn_changed);
    }
    pthread_mutex_unlock(&viewer->model_mutex);
}

static void set_pause(Viewer *viewer, int paused) {
    pthread_mutex_lock(&viewer->control_mutex);
    viewer->paused = paused;
    if (!paused) viewer->step_budget = 0;
    pthread_cond_broadcast(&viewer->control_changed);
    pthread_mutex_unlock(&viewer->control_mutex);
}

static void step_once(Viewer *viewer) {
    pthread_mutex_lock(&viewer->control_mutex);
    viewer->paused = 1;
    viewer->step_budget++;
    pthread_cond_broadcast(&viewer->control_changed);
    pthread_mutex_unlock(&viewer->control_mutex);
}

static void change_delay(Viewer *viewer, int faster) {
    pthread_mutex_lock(&viewer->control_mutex);
    if (faster) viewer->delay_ms = viewer->delay_ms <= 15 ? 0 : viewer->delay_ms / 2;
    else {
        viewer->delay_ms = viewer->delay_ms == 0 ? 15 : viewer->delay_ms * 2;
        if (viewer->delay_ms > 1200) viewer->delay_ms = 1200;
    }
    pthread_cond_broadcast(&viewer->control_changed);
    pthread_mutex_unlock(&viewer->control_mutex);
}

static void set_max_speed(Viewer *viewer) {
    pthread_mutex_lock(&viewer->control_mutex);
    viewer->delay_ms = 0;
    pthread_cond_broadcast(&viewer->control_changed);
    pthread_mutex_unlock(&viewer->control_mutex);
}

static int current_delay(Viewer *viewer, int *paused) {
    pthread_mutex_lock(&viewer->control_mutex);
    int delay = viewer->delay_ms;
    *paused = viewer->paused;
    pthread_mutex_unlock(&viewer->control_mutex);
    return delay;
}

static int previous_visible(Viewer *viewer, int current, int direction) {
    if (viewer->visible_count == 0) return -1;
    int at = 0;
    for (int i = 0; i < viewer->visible_count; i++) {
        if (viewer->visible_ids[i] == current) { at = i; break; }
    }
    at = (at + direction + viewer->visible_count) % viewer->visible_count;
    return viewer->visible_ids[at];
}

static void draw_button(Rectangle bounds, const char *label, int active) {
    Vector2 mouse = GetMousePosition();
    int hover = CheckCollisionPointRec(mouse, bounds);
    Color fill = active ? (Color){40, 131, 146, 255}
                        : (hover ? (Color){53, 69, 88, 255} : (Color){35, 47, 63, 255});
    DrawRectangleRounded(bounds, 0.18f, 6, fill);
    DrawRectangleRoundedLines(bounds, 0.18f, 6, (Color){69, 90, 112, 255});
    int text_width = MeasureText(label, 16);
    DrawText(label, (int)(bounds.x + (bounds.width - text_width) / 2),
             (int)(bounds.y + 9), 16, RAYWHITE);
}

static void draw_button_small(Rectangle bounds, const char *label, int active) {
    Vector2 mouse = GetMousePosition();
    int hover = CheckCollisionPointRec(mouse, bounds);
    Color fill = active ? (Color){40, 131, 146, 255}
                        : (hover ? (Color){53, 69, 88, 255} : (Color){35, 47, 63, 255});
    DrawRectangleRounded(bounds, 0.18f, 6, fill);
    DrawRectangleRoundedLines(bounds, 0.18f, 6, (Color){69, 90, 112, 255});
    int text_width = MeasureText(label, 13);
    DrawText(label, (int)(bounds.x + (bounds.width - text_width) / 2),
             (int)(bounds.y + 9), 13, RAYWHITE);
}

static int draw_panel(Viewer *viewer, int width, int height) {
    int paused = 0;
    int delay = current_delay(viewer, &paused);
    int restarting = viewer_should_cancel(viewer);
    int selected, category, completed, total, done, failed, selected_edges, follow;
    int start_point;
    int visible_edges = 0;
    int degree = 0;
    int knn_ready = 0, knn_count = 0, graph_recall = 0, projection_overlap = 0;
    int knn_ids[EXACT_KNN_K] = {-1, -1, -1, -1, -1};
    int knn_busy = 0;
    unsigned long long events;
    char status[200];
    int neighbors[CONNECTION_ROWS];
    int neighbor_count = 0;
    int neighbor_offset = 0;
    int restart_clicked = 0;

    pthread_mutex_lock(&viewer->model_mutex);
    selected = viewer->selected_point;
    category = viewer->active_category;
    start_point = active_start_point(viewer);
    completed = viewer->completed_points;
    total = viewer->points_in_category;
    done = viewer->indexing_finished;
    failed = viewer->indexing_failed;
    events = viewer->events_seen;
    follow = viewer->follow_current;
    knn_busy = viewer->knn_busy_point == selected ||
               (viewer->knn_request_pending && viewer->knn_requested_point == selected);
    visible_edges = viewer->visible_edge_directions;
    snprintf(status, sizeof(status), "%s", viewer->status);
    if (selected >= 0 && selected < viewer->point_count) {
        degree = (int)viewer->degree[selected];
        EdgeList *edges = &viewer->outgoing[selected];
        selected_edges = edges->count;
        neighbor_offset = viewer->connection_offset;
        int max_offset = edges->count > CONNECTION_ROWS ? edges->count - CONNECTION_ROWS : 0;
        if (neighbor_offset > max_offset) neighbor_offset = max_offset;
        if (neighbor_offset < 0) neighbor_offset = 0;
        neighbor_count = edges->count - neighbor_offset;
        if (neighbor_count > CONNECTION_ROWS) neighbor_count = CONNECTION_ROWS;
        for (int i = 0; i < neighbor_count; i++)
            neighbors[i] = edges->items[neighbor_offset + i];
    } else selected_edges = 0;
    if (viewer->knn_result_ready && viewer->knn_result_point == selected) {
        knn_ready = 1;
        knn_count = viewer->knn_count;
        projection_overlap = viewer->knn_projection_overlap;
        for (int i = 0; i < knn_count; i++) knn_ids[i] = viewer->knn_ids[i];
        EdgeList *edges = &viewer->outgoing[selected];
        for (int i = 0; i < knn_count; i++) {
            for (int j = 0; j < edges->count; j++) {
                if (edges->items[j] == knn_ids[i]) {
                    graph_recall++;
                    break;
                }
            }
        }
    }
    pthread_mutex_unlock(&viewer->model_mutex);

    DrawRectangle(width - PANEL_WIDTH, 0, PANEL_WIDTH, height, (Color){17, 24, 35, 255});
    DrawLine(width - PANEL_WIDTH, 0, width - PANEL_WIDTH, height, (Color){47, 60, 77, 255});
    int x = width - PANEL_WIDTH + 22;
    int right = width - 22;
    DrawText("VAMANA LIVE VIEW", x, 20, 20, RAYWHITE);
    Rectangle restart_button = {(float)(right - 98), 14, 98, 32};
    draw_button(restart_button, restarting ? "Restarting" : "Restart", restarting);
    DrawText(TextFormat("L %d | alpha %.2f | R %d (%d/category) | %d thread(s)",
                        viewer->parameter_L, viewer->parameter_alpha,
                        viewer->parameter_configured_R, viewer->parameter_R,
                        viewer->parameter_threads),
             x, 48, 11, (Color){142, 163, 185, 255});
    Color state_color = restarting ? (Color){255, 201, 82, 255}
                     : done ? (Color){108, 217, 143, 255}
                     : failed ? (Color){242, 98, 96, 255}
                     : paused ? (Color){255, 201, 82, 255}
                     : (Color){77, 211, 190, 255};
    const char *state = restarting ? "RESTARTING"
                       : done ? "COMPLETE" : failed ? "FAILED"
                       : paused ? "PAUSED" : "RUNNING";
    DrawCircle(x + 6, 82, 5, state_color);
    DrawText(state, x + 20, 74, 14, state_color);
    DrawText(TextFormat("Category %d | point %d / %d", category, completed, total),
             x, 101, 13, (Color){202, 213, 224, 255});

    Rectangle b1 = {(float)x, 129, 88, 34};
    Rectangle b2 = {(float)x + 95, 129, 58, 34};
    Rectangle b3 = {(float)x + 160, 129, 58, 34};
    Rectangle b4 = {(float)x + 225, 129, 81, 34};
    Rectangle b5 = {(float)x, 169, 72, 32};
    Rectangle b6 = {(float)x + 78, 169, 78, 32};
    Rectangle b7 = {(float)x + 162, 169, 88, 32};
    Rectangle b8 = {(float)x + 256, 169, 50, 32};
    draw_button(b1, paused ? "Resume" : "Pause", paused);
    draw_button(b2, "Slower", 0);
    draw_button(b3, "Faster", 0);
    draw_button(b4, "Max speed", delay == 0);
    draw_button_small(b5, "Step", 0);
    draw_button_small(b6, "KNN links", viewer->knn_enabled);
    draw_button_small(b7, "Categories", viewer->category_color_mode);
    draw_button_small(b8, "Focus", viewer->focus_enabled);
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
        Vector2 mouse = GetMousePosition();
        if (!restarting && CheckCollisionPointRec(mouse, restart_button)) restart_clicked = 1;
        else if (CheckCollisionPointRec(mouse, b1)) set_pause(viewer, !paused);
        else if (CheckCollisionPointRec(mouse, b2)) change_delay(viewer, 0);
        else if (CheckCollisionPointRec(mouse, b3)) change_delay(viewer, 1);
        else if (CheckCollisionPointRec(mouse, b4)) set_max_speed(viewer);
        else if (CheckCollisionPointRec(mouse, b5)) step_once(viewer);
        else if (CheckCollisionPointRec(mouse, b6)) viewer->knn_enabled = !viewer->knn_enabled;
        else if (CheckCollisionPointRec(mouse, b7))
            viewer->category_color_mode = !viewer->category_color_mode;
        else if (CheckCollisionPointRec(mouse, b8)) viewer->focus_enabled = !viewer->focus_enabled;
    }
    DrawText(TextFormat("Step delay: %d ms | %s", delay,
                         follow ? "following current point" : "manual selection"),
             x, 212, 12, (Color){151, 171, 191, 255});

    DrawText("LIVE STEP", x, 247, 12, (Color){112, 140, 166, 255});
    DrawText(status, x, 266, 11, (Color){232, 239, 247, 255});
    DrawText(TextFormat("Start #%d | step focus %s (H)", start_point,
                        viewer->focus_enabled ? "ON" : "OFF"),
             x, 282, 10, (Color){151, 171, 191, 255});
    int bar_width = right - x;
    DrawRectangle(x, 296, bar_width, 8, (Color){40, 51, 67, 255});
    float progress = total > 0 ? (float)completed / (float)total : 0.0f;
    if (progress > 1.0f) progress = 1.0f;
    DrawRectangle(x, 296, (int)(bar_width * progress), 8, (Color){55, 190, 170, 255});

    DrawText("SELECTED POINT", x, 326, 12, (Color){112, 140, 166, 255});
    if (selected >= 0 && selected < viewer->point_count) {
        int category_value = viewer->dataset->datapoints[selected].category;
        DrawText(TextFormat("#%d", selected), x, 346, 27, RAYWHITE);
        const char *category_text = category_value == -1
            ? "unlabeled" : TextFormat("category %d", category_value);
        DrawText(TextFormat("%s | out-degree %d / %d",
                             category_text, degree, viewer->parameter_R),
                 x, 381, 12, (Color){194, 208, 222, 255});
        if (knn_ready) {
            DrawText(TextFormat("Exact KNN@%d (%dD): graph %d/%d | PCA3D %d/%d",
                                knn_count, viewer->dataset->num_dimensions,
                                graph_recall, knn_count,
                                projection_overlap, knn_count),
                     x, 402, 9, (Color){241, 197, 109, 255});
        } else {
            const char *knn_status = !viewer->knn_thread_started
                ? "Exact KNN worker unavailable"
                : (knn_busy ? "Computing exact neighbors in the background..."
                            : "Exact KNN: pause following (F), then select a point");
            DrawText(knn_status,
                     x, 402, 10, (Color){151, 171, 191, 255});
        }
        if (knn_ready) {
            if (knn_count > 0) {
                char nearest_text[120];
                snprintf(nearest_text, sizeof(nearest_text), "%dD nearest:",
                         viewer->dataset->num_dimensions);
                size_t used = strlen(nearest_text);
                for (int i = 0; i < knn_count && used < sizeof(nearest_text); i++) {
                    int written = snprintf(nearest_text + used, sizeof(nearest_text) - used,
                                           "  #%d", knn_ids[i]);
                    if (written < 0 || (size_t)written >= sizeof(nearest_text) - used) break;
                    used += (size_t)written;
                }
                DrawText(nearest_text, x, 415, 10, (Color){241, 197, 109, 255});
            } else {
                DrawText("No other same-category vectors", x, 415, 10,
                         (Color){151, 171, 191, 255});
            }
        }
        DrawText(TextFormat("outgoing links (%d) | showing %d-%d", selected_edges,
                             selected_edges ? neighbor_offset + 1 : 0,
                             neighbor_offset + neighbor_count),
                 x, 432, 11, (Color){112, 140, 166, 255});
        DrawLine(x, 449, right, 449, (Color){47, 60, 77, 255});
        for (int i = 0; i < neighbor_count; i++) {
            int neighbor = neighbors[i];
            int neighbor_category = (neighbor >= 0 && neighbor < viewer->point_count)
                ? viewer->dataset->datapoints[neighbor].category : -1;
            DrawText(neighbor_category == -1
                         ? TextFormat("%02d   #%d   unlabeled", neighbor_offset + i + 1, neighbor)
                         : TextFormat("%02d   #%d   category %d", neighbor_offset + i + 1,
                                      neighbor, neighbor_category),
                     x + 3, 458 + i * 20, 12, (Color){207, 220, 233, 255});
        }
        int remaining = selected_edges - neighbor_offset - neighbor_count;
        if (remaining > 0) {
            DrawText(TextFormat("... and %d more below", remaining),
                     x + 3, 458 + neighbor_count * 20, 12, (Color){151, 171, 191, 255});
        }
    } else {
        DrawText("waiting for first graph event", x, 350, 13, GRAY);
    }

    int legend_y = height - 150;
    if (viewer->category_color_mode) {
        DrawText("CATEGORY COLORS | category labels", x, legend_y, 12,
                 (Color){190, 204, 218, 255});
        int count = viewer->dataset->filterInfo.num_filters;
        int shown = count < 4 ? count : 4;
        for (int i = 0; i < shown; i++) {
            int label = viewer->dataset->filterInfo.filtersPoints[i].filter_index;
            int sx = x + i * 72;
            DrawCircle(sx + 5, legend_y + 27, 5, category_color(label));
            DrawText(TextFormat("%d", label), sx + 14, legend_y + 20, 10,
                     (Color){190, 204, 218, 255});
        }
        if (count > shown)
            DrawText(TextFormat("+%d", count - shown), x + shown * 72,
                     legend_y + 20, 10, (Color){142, 163, 185, 255});
    } else {
        DrawText("HEAT | outgoing degree", x, legend_y, 12, (Color){190, 204, 218, 255});
        for (int i = 0; i < 5; i++) {
            DrawRectangle(x + i * 55, legend_y + 21, 56, 9,
                          heat_color((float)i / 4.0f));
        }
        DrawText("0 links", x, legend_y + 36, 11, (Color){142, 163, 185, 255});
        DrawText(TextFormat("%d links", viewer->parameter_R), right - 52,
                 legend_y + 36, 11, (Color){142, 163, 185, 255});
    }
    DrawText("C categories", x, legend_y + 51, 10, (Color){190, 204, 218, 255});
    DrawText("red: pruned", x + 90, legend_y + 51, 10, (Color){244, 104, 103, 255});
    DrawText("purple: witness", x + 170, legend_y + 51, 10,
             (Color){201, 142, 255, 255});
    DrawText(TextFormat("%d nodes | %d shown | %d edge directions | %llu events",
                        viewer->point_count, viewer->visible_count, visible_edges, events),
             x, height - 47, 10,
             (Color){142, 163, 185, 255});
    DrawText("Space pause | N step | +/- pace | M max | F follow | KNN | C colors",
             16, height - 25, 12, (Color){191, 207, 222, 255});
    return restart_clicked;
}

static void handle_input(Viewer *viewer, int graph_width, float *yaw, float *pitch,
                         float *distance) {
    if (IsKeyPressed(KEY_SPACE)) {
        int paused = 0;
        (void)current_delay(viewer, &paused);
        set_pause(viewer, !paused);
    }
    if (IsKeyPressed(KEY_N)) step_once(viewer);
    if (IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD)) change_delay(viewer, 1);
    if (IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT)) change_delay(viewer, 0);
    if (IsKeyPressed(KEY_M)) set_max_speed(viewer);
    if (IsKeyPressed(KEY_K)) viewer->knn_enabled = !viewer->knn_enabled;
    if (IsKeyPressed(KEY_C)) viewer->category_color_mode = !viewer->category_color_mode;
    if (IsKeyPressed(KEY_H)) viewer->focus_enabled = !viewer->focus_enabled;
    if (IsKeyPressed(KEY_F)) {
        pthread_mutex_lock(&viewer->model_mutex);
        viewer->follow_current = !viewer->follow_current;
        if (viewer->follow_current && viewer->current_point >= 0)
            viewer->selected_point = viewer->current_point;
        viewer->connection_offset = 0;
        pthread_mutex_unlock(&viewer->model_mutex);
    }
    if (IsKeyPressed(KEY_LEFT) || IsKeyPressed(KEY_RIGHT)) {
        int direction = IsKeyPressed(KEY_RIGHT) ? 1 : -1;
        pthread_mutex_lock(&viewer->model_mutex);
        int selected = previous_visible(viewer, viewer->selected_point, direction);
        viewer->selected_point = selected;
        viewer->follow_current = 0;
        viewer->connection_offset = 0;
        pthread_mutex_unlock(&viewer->model_mutex);
    }
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        viewer->graph_drag_active = GetMouseX() < graph_width;
        viewer->graph_drag_moved = 0;
    }
    if (viewer->graph_drag_active && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        Vector2 delta = GetMouseDelta();
        if (fabsf(delta.x) > 0.5f || fabsf(delta.y) > 0.5f)
            viewer->graph_drag_moved = 1;
        *yaw -= delta.x * 0.006f;
        *pitch += delta.y * 0.006f;
        if (*pitch < -1.35f) *pitch = -1.35f;
        if (*pitch > 1.35f) *pitch = 1.35f;
    } else if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        Vector2 delta = GetMouseDelta();
        *yaw -= delta.x * 0.006f;
        *pitch += delta.y * 0.006f;
        if (*pitch < -1.35f) *pitch = -1.35f;
        if (*pitch > 1.35f) *pitch = 1.35f;
    }
    float wheel = GetMouseWheelMove();
    if (wheel != 0.0f && GetMouseX() >= graph_width && GetMouseY() >= 430) {
        pthread_mutex_lock(&viewer->model_mutex);
        viewer->connection_offset -= (int)(wheel * 4.0f);
        if (viewer->connection_offset < 0) viewer->connection_offset = 0;
        pthread_mutex_unlock(&viewer->model_mutex);
    } else if (wheel != 0.0f) {
        *distance *= powf(0.85f, wheel);
        if (*distance < 7.0f) *distance = 7.0f;
        if (*distance > 100.0f) *distance = 100.0f;
    }
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
        int select_after_click = viewer->graph_drag_active && !viewer->graph_drag_moved &&
                                 GetMouseX() < graph_width;
        viewer->graph_drag_active = 0;
        if (!select_after_click) return;
        Vector2 mouse = GetMousePosition();
        float best_distance = 12.0f;
        int best_point = -1;
        pthread_mutex_lock(&viewer->model_mutex);
        for (int i = 0; i < viewer->visible_count; i++) {
            int id = viewer->visible_ids[i];
            Vector2 screen = viewer->screen_positions[id];
            float dx = screen.x - mouse.x;
            float dy = screen.y - mouse.y;
            float distance_squared = dx * dx + dy * dy;
            if (distance_squared < best_distance * best_distance) {
                best_distance = sqrtf(distance_squared);
                best_point = id;
            }
        }
        if (best_point < 0 && viewer->current_point >= 0) {
            int id = viewer->current_point;
            Vector2 screen = viewer->screen_positions[id];
            float dx = screen.x - mouse.x;
            float dy = screen.y - mouse.y;
            if (dx * dx + dy * dy < best_distance * best_distance) best_point = id;
        }
        if (best_point >= 0) {
            viewer->selected_point = best_point;
            viewer->connection_offset = 0;
            viewer->follow_current = 0;
        }
        pthread_mutex_unlock(&viewer->model_mutex);
    }
}

static int build_dataset_view(DatasetInfo *source, int limit, DatasetInfo *view,
                              int *is_subset) {
    *is_subset = limit > 0 && limit < source->num_vectors;
    if (!*is_subset) {
        *view = *source;
        return 1;
    }
    *view = *source;
    view->num_vectors = limit;
    view->filterInfo.filtersPoints = (filterPoint *)calloc(1, sizeof(filterPoint));
    if (!view->filterInfo.filtersPoints) return 0;

    int one_category = 1;
    int category = source->datapoints[0].category;
    for (int i = 1; i < limit; i++) {
        if (source->datapoints[i].category != category) {
            one_category = 0;
            break;
        }
    }
    if (one_category) {
        int *indexes = (int *)malloc((size_t)limit * sizeof(int));
        if (!indexes) {
            free(view->filterInfo.filtersPoints);
            view->filterInfo.filtersPoints = NULL;
            return 0;
        }
        view->filterInfo.filtersPoints[0].filter_index = category;
        view->filterInfo.filtersPoints[0].count = limit;
        view->filterInfo.filtersPoints[0].point_indexes = indexes;
        view->filterInfo.num_filters = 1;
        for (int i = 0; i < limit; i++) indexes[i] = i;
        return 1;
    }

    view->filterInfo.num_filters = 0;
    view->filterInfo.filtersPoints[0].filter_index = -1;
    view->filterInfo.filtersPoints[0].point_indexes = NULL;
    for (int i = 0; i < limit; i++) {
        add_or_increment_filter(&view->filterInfo,
                                source->datapoints[i].category, i);
    }
    sort_filter_info(view);
    return 1;
}

static void free_dataset_view(DatasetInfo *view, int is_subset) {
    if (!is_subset) return;
    for (int i = 0; i < view->filterInfo.num_filters; i++)
        free(view->filterInfo.filtersPoints[i].point_indexes);
    free(view->filterInfo.filtersPoints);
}

static void destroy_viewer(Viewer *viewer) {
    if (viewer->knn_thread_started) {
        pthread_mutex_lock(&viewer->model_mutex);
        viewer->knn_shutdown = 1;
        pthread_cond_broadcast(&viewer->knn_changed);
        pthread_mutex_unlock(&viewer->model_mutex);
        pthread_join(viewer->knn_thread, NULL);
        viewer->knn_thread_started = 0;
    }
    if (viewer->outgoing) {
        for (int i = 0; i < viewer->point_count; i++) free(viewer->outgoing[i].items);
    }
    free(viewer->outgoing);
    free(viewer->render_lines);
    free(viewer->snapshot_degree);
    free(viewer->degree);
    free(viewer->start_points);
    free(viewer->focus_stamps);
    free(viewer->focus_roles);
    free(viewer->snapshot_roles);
    free(viewer->search_neighbors.items);
    free(viewer->prune_candidates.items);
    free(viewer->visible_ids);
    free(viewer->visible);
    free(viewer->screen_positions);
    free(viewer->positions);
    pthread_cond_destroy(&viewer->knn_changed);
    pthread_cond_destroy(&viewer->control_changed);
    pthread_mutex_destroy(&viewer->control_mutex);
    pthread_mutex_destroy(&viewer->model_mutex);
}

static void free_loaded_dataset(DatasetInfo *dataset, int graph_owned_points) {
    if (!dataset) return;
    if (graph_owned_points < 0) graph_owned_points = 0;
    if (graph_owned_points > dataset->num_vectors) graph_owned_points = dataset->num_vectors;
    if (dataset->datapoints) {
        for (int i = graph_owned_points; i < dataset->num_vectors; i++)
            free(dataset->datapoints[i].vectors);
    }
    if (dataset->filterInfo.filtersPoints) {
        for (int i = 0; i < dataset->filterInfo.num_filters; i++)
            free(dataset->filterInfo.filtersPoints[i].point_indexes);
    }
    free(dataset->filterInfo.filtersPoints);
    free(dataset->datapoints);
    free(dataset);
}

/* Read standard fvecs records (uint32 dimension followed by that many floats).
   category -1 places every unlabeled vector into one stitched graph. */
static DatasetInfo *read_unlabeled_fvecs(const char *filename) {
    FILE *file = fopen(filename, "rb");
    if (!file) {
        perror("Could not open fvecs dataset");
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return NULL;
    }
    long file_bytes = ftell(file);
    uint32_t dimensions = 0;
    rewind(file);
    if (file_bytes < (long)(sizeof(uint32_t) + 3 * sizeof(float)) ||
        fread(&dimensions, sizeof(dimensions), 1, file) != 1 ||
        dimensions < 3 || dimensions > FVECS_DIMENSION_LIMIT) {
        fprintf(stderr, "Invalid fvecs file (expected dimensions between 3 and %d): %s\n",
                FVECS_DIMENSION_LIMIT, filename);
        fclose(file);
        return NULL;
    }
    const long record_bytes = (long)(sizeof(uint32_t) + dimensions * sizeof(float));
    if (file_bytes % record_bytes != 0 || file_bytes / record_bytes > 2147483647L) {
        fprintf(stderr, "Invalid fvecs file size or truncated record: %s\n", filename);
        fclose(file);
        return NULL;
    }
    int point_count = (int)(file_bytes / record_bytes);
    rewind(file);

    DatasetInfo *dataset = (DatasetInfo *)calloc(1, sizeof(DatasetInfo));
    if (!dataset) {
        fclose(file);
        return NULL;
    }
    dataset->num_vectors = point_count;
    dataset->num_dimensions = (int)dimensions;
    dataset->datapoints = (DataPoint *)calloc((size_t)point_count, sizeof(DataPoint));
    dataset->filterInfo.filtersPoints = (filterPoint *)calloc(1, sizeof(filterPoint));
    if (dataset->datapoints && dataset->filterInfo.filtersPoints) {
        dataset->filterInfo.filtersPoints[0].filter_index = -1;
        dataset->filterInfo.filtersPoints[0].count = point_count;
        dataset->filterInfo.filtersPoints[0].point_indexes =
            (int *)malloc((size_t)point_count * sizeof(int));
    }
    if (!dataset->datapoints || !dataset->filterInfo.filtersPoints ||
        !dataset->filterInfo.filtersPoints[0].point_indexes) {
        fclose(file);
        free_loaded_dataset(dataset, 0);
        return NULL;
    }
    dataset->filterInfo.num_filters = 1;

    printf("Reading unlabeled %uD fvecs dataset from %s (%d vectors): ",
           dimensions, filename, point_count);
    for (int i = 0; i < point_count; i++) {
        uint32_t record_dimensions = 0;
        float *vector = (float *)malloc((size_t)dimensions * sizeof(float));
        if (!vector || fread(&record_dimensions, sizeof(record_dimensions), 1, file) != 1 ||
            record_dimensions != dimensions ||
            fread(vector, sizeof(float), dimensions, file) != dimensions) {
            fprintf(stderr, "\nInvalid or truncated fvecs record %d in %s\n", i, filename);
            free(vector);
            fclose(file);
            free_loaded_dataset(dataset, 0);
            return NULL;
        }
        dataset->datapoints[i].point_index = i;
        dataset->datapoints[i].category = -1;
        dataset->datapoints[i].timestamp = 0.0f;
        dataset->datapoints[i].vectors = vector;
        dataset->filterInfo.filtersPoints[0].point_indexes[i] = i;
    }
    fclose(file);
    printf("Done. All vectors assigned to category -1.\n");
    return dataset;
}

static void print_usage(const char *program) {
    fprintf(stderr,
        "Usage: %s [-b dataset.bin] [-L search-width] [-R max-degree] [-a alpha] [-t threads]\n"
        "          [--fvecs] [--max-points N] [--graph output.bin] [--trace events.csv]\n"
        "          [--max-speed] [--screenshot out.png] [--screenshot-events N]\n"
        "          --fvecs reads standard category-free fvecs records (3 to 256 dimensions).\n"
        "Example: %s -b testSets/dummy-data.bin --max-points 500 --seed 42 -L 100 -R 30 -a 1.2 -t 1\n"
        "         %s -b path/to/unlabeled.fvecs --fvecs --max-points 500 -L 100 -R 30 -a 1.2 -t 1\n",
        program, program, program);
}

int main(int argc, char **argv) {
    const char *base_file = "testSets/dummy-data.bin";
    const char *graph_path = NULL;
    const char *trace_path = NULL;
    const char *screenshot_path = NULL;
    int screenshot_events = 0;
    int max_speed = 0;
    int input_fvecs = 0;
    int L = 100, R = 30, threads = 1, max_points = 0;
    float alpha = 1.2f;
    unsigned int seed = (unsigned int)time(NULL);
    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "-b") || !strcmp(argv[i], "--base")) && i + 1 < argc)
            base_file = argv[++i];
        else if (!strcmp(argv[i], "--fvecs")) input_fvecs = 1;
        else if (!strcmp(argv[i], "-L") && i + 1 < argc) {
            if (!parse_int(argv[++i], &L)) { print_usage(argv[0]); return 2; }
        } else if (!strcmp(argv[i], "-R") && i + 1 < argc) {
            if (!parse_int(argv[++i], &R)) { print_usage(argv[0]); return 2; }
        } else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
            if (!parse_int(argv[++i], &threads)) { print_usage(argv[0]); return 2; }
        } else if (!strcmp(argv[i], "-a") && i + 1 < argc) {
            char *end = NULL;
            alpha = strtof(argv[++i], &end);
            if (!end || *end || !isfinite(alpha) || alpha <= 0.0f) {
                print_usage(argv[0]); return 2;
            }
        } else if (!strcmp(argv[i], "--max-points") && i + 1 < argc) {
            if (!parse_int(argv[++i], &max_points)) { print_usage(argv[0]); return 2; }
        } else if (!strcmp(argv[i], "--graph") && i + 1 < argc)
            graph_path = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            int parsed_seed = 0;
            if (!parse_int(argv[++i], &parsed_seed)) { print_usage(argv[0]); return 2; }
            seed = (unsigned int)parsed_seed;
        } else if (!strcmp(argv[i], "--trace") && i + 1 < argc)
            trace_path = argv[++i];
        else if (!strcmp(argv[i], "--screenshot") && i + 1 < argc)
            screenshot_path = argv[++i];
        else if (!strcmp(argv[i], "--screenshot-events") && i + 1 < argc) {
            if (!parse_int(argv[++i], &screenshot_events)) { print_usage(argv[0]); return 2; }
        } else if (!strcmp(argv[i], "--max-speed"))
            max_speed = 1;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]); return 0;
        } else {
            print_usage(argv[0]); return 2;
        }
    }
    if (R < 2 || threads < 1) { print_usage(argv[0]); return 2; }

    srand(seed);
    DatasetInfo *loaded = input_fvecs
        ? read_unlabeled_fvecs(base_file) : read_dataset(base_file);
    if (!loaded) {
        fprintf(stderr, "Could not load dataset: %s\n", base_file);
        return 1;
    }
    if (max_points > loaded->num_vectors) max_points = loaded->num_vectors;

    DatasetInfo dataset_view;
    int is_subset = 0;
    if (!build_dataset_view(loaded, max_points, &dataset_view, &is_subset)) {
        fprintf(stderr, "Could not create the requested dataset view.\n");
        free_loaded_dataset(loaded, 0);
        return 1;
    }
    if (dataset_view.filterInfo.num_filters == 0) {
        fprintf(stderr, "The selected dataset contains no indexable points.\n");
        free_dataset_view(&dataset_view, is_subset);
        free_loaded_dataset(loaded, 0);
        return 1;
    }
    if (threads > dataset_view.filterInfo.num_filters)
        threads = dataset_view.filterInfo.num_filters;

    Viewer viewer;
    memset(&viewer, 0, sizeof(viewer));
    viewer.dataset = &dataset_view;
    viewer.point_count = dataset_view.num_vectors;
    viewer.category_count = dataset_view.filterInfo.num_filters;
    viewer.parameter_R = R / 2;
    viewer.parameter_configured_R = R;
    viewer.parameter_L = L;
    viewer.parameter_alpha = alpha;
    viewer.parameter_threads = threads;
    viewer.delay_ms = max_speed ? 0 : 70;
    viewer.active_category = -1;
    viewer.knn_enabled = 1;
    viewer.focus_enabled = 1;
    viewer.knn_requested_point = -1;
    viewer.knn_busy_point = -1;
    viewer.knn_result_point = -1;
    pthread_mutex_init(&viewer.model_mutex, NULL);
    pthread_mutex_init(&viewer.control_mutex, NULL);
    pthread_cond_init(&viewer.control_changed, NULL);
    pthread_cond_init(&viewer.knn_changed, NULL);
    if (trace_path) {
        viewer.trace_file = fopen(trace_path, "w");
        if (!viewer.trace_file) {
            perror("Could not open trace file");
            free_dataset_view(&dataset_view, is_subset);
            destroy_viewer(&viewer);
            free_loaded_dataset(loaded, 0);
            return 1;
        }
        fprintf(viewer.trace_file,
                "event,category,completed,total,source,target,witness,candidates,selected\n");
    }
    if (!build_projection(&viewer)) {
        fprintf(stderr, "Not enough memory for the projected point cloud.\n");
        if (viewer.trace_file) fclose(viewer.trace_file);
        free_dataset_view(&dataset_view, is_subset);
        destroy_viewer(&viewer);
        free_loaded_dataset(loaded, 0);
        return 1;
    }

    GraphObserver observer = {apply_event, &viewer, viewer_should_cancel};
    FILE *results = tmpfile();
    if (!results) {
        perror("Could not create temporary indexing log");
        if (viewer.trace_file) fclose(viewer.trace_file);
        free_dataset_view(&dataset_view, is_subset);
        destroy_viewer(&viewer);
        free_loaded_dataset(loaded, 0);
        return 1;
    }
    IndexTask task;
    memset(&task, 0, sizeof(task));
    task.viewer = &viewer;
    task.observer = &observer;
    task.dataset = &dataset_view;
    task.L = L;
    task.R_small = R / 2;
    task.alpha = alpha;
    task.threads = threads;
    task.results = results;
    if (pthread_create(&viewer.knn_thread, NULL, exact_knn_worker, &viewer) == 0) {
        viewer.knn_thread_started = 1;
    } else {
        fprintf(stderr, "Warning: exact KNN comparison worker could not start.\n");
    }

    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
    InitWindow(WINDOW_WIDTH, WINDOW_HEIGHT, "Vamana Indexing - Live Graph");
    SetTargetFPS(60);
    Camera3D camera = {0};
    float yaw = 0.85f, pitch = 0.38f, camera_distance = 34.0f;
    int graph_width = GetScreenWidth() - PANEL_WIDTH;
    int indexing_started = 0;
    int restart_pending = 0;
    int screenshot_wait_frames = -1;
    int screenshot_paused = 0;

    while (!WindowShouldClose()) {
        int width = GetScreenWidth();
        int height = GetScreenHeight();
        graph_width = width - PANEL_WIDTH;
        if (graph_width < 400) graph_width = 400;
        handle_input(&viewer, graph_width, &yaw, &pitch, &camera_distance);
        request_exact_knn(&viewer);
        if (!indexing_started) {
            task.finished = 0;
            if (pthread_create(&task.thread, NULL, index_worker, &task) != 0) {
                pthread_mutex_lock(&viewer.model_mutex);
                viewer.indexing_failed = 1;
                task.finished = 1;
                snprintf(viewer.status, sizeof(viewer.status), "Could not start indexing worker");
                pthread_mutex_unlock(&viewer.model_mutex);
            } else {
                task.started = 1;
            }
            indexing_started = 1;
        }

        camera.target = (Vector3){0.0f, 0.0f, 0.0f};
        camera.position = (Vector3){
            camera_distance * cosf(pitch) * sinf(yaw),
            camera_distance * sinf(pitch),
            camera_distance * cosf(pitch) * cosf(yaw)
        };
        camera.up = (Vector3){0.0f, 1.0f, 0.0f};
        camera.fovy = 45.0f;
        camera.projection = CAMERA_PERSPECTIVE;

        BeginDrawing();
        ClearBackground((Color){10, 15, 24, 255});
        BeginMode3D(camera);
        DrawGrid(20, 1.0f);
        DrawLine3D((Vector3){-19.0f, 0.0f, 0.0f}, (Vector3){19.0f, 0.0f, 0.0f},
                   (Color){218, 100, 104, 150});
        DrawLine3D((Vector3){0.0f, -19.0f, 0.0f}, (Vector3){0.0f, 19.0f, 0.0f},
                   (Color){105, 202, 143, 150});
        DrawLine3D((Vector3){0.0f, 0.0f, -19.0f}, (Vector3){0.0f, 0.0f, 19.0f},
                   (Color){100, 163, 231, 150});
        pthread_mutex_lock(&viewer.model_mutex);
        int selected = viewer.selected_point;
        int current_point = viewer.current_point;
        int source = viewer.highlight_source;
        int target = viewer.highlight_target;
        int witness = viewer.highlight_witness;
        VamanaEventType last_event = viewer.last_event;
        int start_point = active_start_point(&viewer);
        int focus_enabled = viewer.focus_enabled;
        int focus_active = focus_enabled && viewer.focus_mode != FOCUS_NONE;
        int focus_mode = viewer.focus_mode;
        int expanded_point = viewer.search_expanded_point;
        int prune_source = viewer.prune_source;
        int trail[SEARCH_TRAIL_LIMIT];
        int trail_count = viewer.search_visit_count;
        if (trail_count > SEARCH_TRAIL_LIMIT) trail_count = SEARCH_TRAIL_LIMIT;
        memcpy(trail, viewer.search_visits, (size_t)trail_count * sizeof(int));
        int knn_count = viewer.knn_result_ready && viewer.knn_result_point == selected
            ? viewer.knn_count : 0;
        int knn_ids[EXACT_KNN_K] = {-1, -1, -1, -1, -1};
        for (int i = 0; i < knn_count; i++) knn_ids[i] = viewer.knn_ids[i];
        float point_radius = viewer.visible_count <= 800 ? 0.13f
                           : viewer.visible_count <= 4000 ? 0.075f : 0.04f;

        /* Cache graph lines until an edge event changes the model. This avoids
           rescanning every adjacency list while paused or at idle FPS. */
        if (!viewer.graph_snapshot_initialized ||
            viewer.cached_graph_revision != viewer.graph_revision) {
            viewer.render_line_count = 0;
            for (int i = 0; i < viewer.visible_count; i++) {
                int from = viewer.visible_ids[i];
                EdgeList *edges = &viewer.outgoing[from];
                for (int e = 0; e < edges->count; e++) {
                    int to = edges->items[e];
                    if (to < 0 || to >= viewer.point_count || !viewer.visible[to]) continue;
                    (void)append_render_line(&viewer, viewer.positions[from], viewer.positions[to],
                                             (Color){92, 137, 177, 55});
                }
            }
            viewer.graph_line_count = viewer.render_line_count;
            viewer.cached_graph_revision = viewer.graph_revision;
            viewer.graph_snapshot_initialized = 1;
        }
        viewer.render_line_count = viewer.graph_line_count;
        for (int i = 0; i < viewer.visible_count; i++) {
            int id = viewer.visible_ids[i];
            viewer.snapshot_degree[id] = viewer.degree[id];
            viewer.snapshot_roles[id] = viewer.focus_stamps[id] == viewer.focus_generation
                ? viewer.focus_roles[id]
                : (id == start_point ? ROLE_START : 0);
        }
        if (!focus_active && selected >= 0 && selected < viewer.point_count) {
            EdgeList *edges = &viewer.outgoing[selected];
            for (int i = 0; i < edges->count; i++) {
                int neighbor = edges->items[i];
                if (neighbor < 0 || neighbor >= viewer.point_count || !viewer.visible[neighbor]) continue;
                (void)append_render_line(&viewer, viewer.positions[selected],
                                         viewer.positions[neighbor],
                                         (Color){61, 194, 196, 170});
            }
        }
        if (!focus_active && viewer.knn_enabled && selected >= 0 &&
            selected < viewer.point_count) {
            for (int i = 0; i < knn_count; i++) {
                int neighbor = knn_ids[i];
                if (neighbor < 0 || neighbor >= viewer.point_count || !viewer.visible[neighbor]) continue;
                (void)append_render_line(&viewer, viewer.positions[selected],
                                         viewer.positions[neighbor],
                                         (Color){255, 197, 91, 235});
            }
        }
        if (focus_active && focus_mode == FOCUS_SEARCH && expanded_point >= 0 &&
            expanded_point < viewer.point_count) {
            for (int i = 0; i < viewer.search_neighbors.count; i++) {
                int neighbor = viewer.search_neighbors.items[i];
                if (neighbor < 0 || neighbor >= viewer.point_count ||
                    !viewer.visible[expanded_point] || !viewer.visible[neighbor]) continue;
                (void)append_render_line(&viewer, viewer.positions[expanded_point],
                                         viewer.positions[neighbor],
                                         (Color){67, 216, 231, 235});
            }
        }
        if (focus_active && focus_mode == FOCUS_PRUNE && prune_source >= 0 &&
            prune_source < viewer.point_count && viewer.visible[prune_source]) {
            for (int i = 0; i < viewer.prune_candidates.count; i++) {
                int candidate = viewer.prune_candidates.items[i];
                if (candidate < 0 || candidate >= viewer.point_count ||
                    !viewer.visible[candidate]) continue;
                (void)append_render_line(&viewer, viewer.positions[prune_source],
                                         viewer.positions[candidate],
                                         (Color){177, 115, 232, 155});
            }
        }
        if (focus_enabled && source >= 0 && source < viewer.point_count && target >= 0 &&
            target < viewer.point_count && last_event != VAMANA_EVENT_SEARCH_VISIT &&
            (selected != source || last_event == VAMANA_EVENT_CANDIDATE_PRUNED ||
             last_event == VAMANA_EVENT_PRUNE_SELECT)) {
            Color event_color = last_event == VAMANA_EVENT_CANDIDATE_PRUNED
                ? (Color){244, 82, 81, 255} : (Color){255, 210, 74, 255};
            (void)append_render_line(&viewer, viewer.positions[source],
                                     viewer.positions[target], event_color);
        }
        if (focus_enabled && last_event == VAMANA_EVENT_CANDIDATE_PRUNED &&
            witness >= 0 && witness < viewer.point_count && target >= 0 &&
            target < viewer.point_count) {
            (void)append_render_line(&viewer, viewer.positions[witness],
                                     viewer.positions[target],
                                     (Color){190, 112, 255, 230});
        }
        pthread_mutex_unlock(&viewer.model_mutex);

        rlBegin(RL_LINES);
        for (int i = 0; i < viewer.render_line_count; i++) {
            RenderLine line = viewer.render_lines[i];
            if (focus_active && i < viewer.graph_line_count) line.color.a = 18;
            rlColor4ub(line.color.r, line.color.g, line.color.b, line.color.a);
            rlVertex3f(line.from.x, line.from.y, line.from.z);
            rlVertex3f(line.to.x, line.to.y, line.to.z);
        }
        rlEnd();

        int sphere_rings = viewer.visible_count <= 800 ? 6
                         : viewer.visible_count <= 4000 ? 4 : 3;
        int sphere_slices = viewer.visible_count <= 800 ? 8
                          : viewer.visible_count <= 4000 ? 6 : 4;
        for (int i = 0; i < viewer.visible_count; i++) {
            int id = viewer.visible_ids[i];
            Color color = viewer.category_color_mode
                ? category_color(viewer.dataset->datapoints[id].category)
                : heat_color((float)viewer.snapshot_degree[id] / (float)(viewer.parameter_R > 0
                            ? viewer.parameter_R : 1));
            float radius = point_radius;
            unsigned char role = viewer.snapshot_roles[id];
            if (focus_active && role == 0) {
                color = blend_color(color, (Color){17, 24, 35, 255}, 0.84f);
                radius *= 0.58f;
            } else if (focus_active && role == ROLE_FRONTIER) {
                color = blend_color(color, (Color){66, 205, 229, 255}, 0.58f);
            } else if (focus_active && role == ROLE_VISITED) {
                color = blend_color(color, (Color){255, 151, 74, 255}, 0.55f);
            } else if (focus_active && role == ROLE_START) {
                color = blend_color(color, (Color){255, 194, 87, 255}, 0.62f);
            } else if (focus_active && role == ROLE_PRUNE_CANDIDATE) {
                color = blend_color(color, (Color){177, 115, 232, 255}, 0.62f);
            } else if (focus_active && role == ROLE_REJECTED) {
                color = (Color){244, 82, 81, 255};
            } else if (focus_active && role == ROLE_WITNESS) {
                color = (Color){190, 112, 255, 255};
            } else if (focus_active && role == ROLE_ACTIVE) {
                color = blend_color(color, (Color){255, 225, 113, 255}, 0.72f);
                radius *= 1.16f;
            }
            DrawSphereEx(viewer.positions[id], radius,
                         sphere_rings, sphere_slices, color);
            viewer.screen_positions[id] = GetWorldToScreen(viewer.positions[id], camera);
            if (focus_active && role == ROLE_FRONTIER)
                DrawSphereWires(viewer.positions[id], radius * 1.45f, 5, 6,
                                (Color){67, 216, 231, 225});
            else if (focus_active && role == ROLE_PRUNE_CANDIDATE)
                DrawSphereWires(viewer.positions[id], radius * 1.45f, 5, 6,
                                (Color){177, 115, 232, 225});
            else if (focus_active && role == ROLE_REJECTED)
                DrawSphereWires(viewer.positions[id], radius * 1.55f, 5, 6,
                                (Color){244, 82, 81, 255});
            else if (focus_active && role == ROLE_WITNESS)
                DrawSphereWires(viewer.positions[id], radius * 1.55f, 5, 6,
                                (Color){190, 112, 255, 255});
        }
        int trail_start = trail_count > SEARCH_TRAIL_DRAW_LIMIT
            ? trail_count - SEARCH_TRAIL_DRAW_LIMIT : 0;
        for (int i = trail_start; focus_enabled && focus_mode != FOCUS_PRUNE &&
                                i < trail_count; i++) {
            int id = trail[i];
            if (id < 0 || id >= viewer.point_count) continue;
            unsigned char alpha = (unsigned char)(95 +
                150 * (i - trail_start + 1) / (trail_count - trail_start));
            DrawSphereWires(viewer.positions[id], point_radius * 1.7f,
                            5, 6, (Color){255, 157, 73, alpha});
        }
        if (focus_enabled && current_point >= 0 && current_point < viewer.point_count) {
            int id = current_point;
            DrawSphereEx(viewer.positions[id], point_radius * 1.35f, 8, 10,
                         (Color){255, 224, 88, 255});
            viewer.screen_positions[id] = GetWorldToScreen(viewer.positions[id], camera);
        }
        if (selected >= 0 && selected < viewer.point_count) {
            DrawSphereWires(viewer.positions[selected], point_radius * 1.9f, 8, 10,
                            (Color){247, 248, 255, 255});
        }
        if (focus_enabled && start_point >= 0 && start_point < viewer.point_count &&
            viewer.visible[start_point]) {
            DrawSphereWires(viewer.positions[start_point], point_radius * 2.5f, 8, 10,
                            (Color){255, 194, 87, 255});
        }
        EndMode3D();
        if (focus_enabled && start_point >= 0 && start_point < viewer.point_count &&
            viewer.visible[start_point]) {
            Vector2 start_screen = viewer.screen_positions[start_point];
            DrawText("START", (int)start_screen.x + 7, (int)start_screen.y - 8,
                     10, (Color){255, 211, 130, 255});
        }
        DrawRectangle(0, 0, graph_width, 58, (Color){10, 15, 24, 220});
        DrawText(TextFormat("PCA %dD -> 3D  |  PC1 %.1f%%  PC2 %.1f%%  PC3 %.1f%%  |  %d-point sample",
                            viewer.dataset->num_dimensions,
                            viewer.pca_explained[0], viewer.pca_explained[1],
                            viewer.pca_explained[2], viewer.pca_sample_count),
                 16, 9, 14, (Color){214, 226, 239, 255});
        DrawText("Drag orbit | START gold | visited orange | expansion cyan | prune candidates violet | rejected red | witness purple | dim = outside step | H focus",
                 16, 31, 11, (Color){144, 172, 198, 255});
        Vector2 pc1_label = GetWorldToScreen((Vector3){19.5f, 0.0f, 0.0f}, camera);
        Vector2 pc2_label = GetWorldToScreen((Vector3){0.0f, 19.5f, 0.0f}, camera);
        Vector2 pc3_label = GetWorldToScreen((Vector3){0.0f, 0.0f, 19.5f}, camera);
        DrawText("PC1", (int)pc1_label.x, (int)pc1_label.y, 12, (Color){238, 133, 134, 255});
        DrawText("PC2", (int)pc2_label.x, (int)pc2_label.y, 12, (Color){133, 224, 167, 255});
        DrawText("PC3", (int)pc3_label.x, (int)pc3_label.y, 12, (Color){135, 185, 246, 255});
        DrawFPS(graph_width - 85, 16);
        int restart_clicked = draw_panel(&viewer, width, height);
        EndDrawing();

        if (screenshot_path) {
            int ready = 0;
            pthread_mutex_lock(&viewer.model_mutex);
            if (screenshot_events > 0) {
                if (viewer.events_seen >= (unsigned long long)screenshot_events ||
                    viewer.indexing_finished) {
                    ready = 1;
                }
            } else {
                if (viewer.indexing_finished && viewer.knn_result_ready &&
                    viewer.knn_result_point == viewer.selected_point) {
                    ready = 1;
                }
            }
            pthread_mutex_unlock(&viewer.model_mutex);

            if (ready) {
                if (screenshot_events > 0 && !screenshot_paused) {
                    set_pause(&viewer, 1);
                    screenshot_paused = 1;
                }
                if (screenshot_wait_frames < 0) screenshot_wait_frames = 3;
                else if (screenshot_wait_frames > 0) screenshot_wait_frames--;
                else {
                    Image shot = LoadImageFromScreen();
                    if (!ExportImage(shot, screenshot_path)) {
                        fprintf(stderr, "Failed to export screenshot to %s\n", screenshot_path);
                    }
                    UnloadImage(shot);
                    break;
                }
            }
        }

        if (restart_clicked && !restart_pending) {
            restart_pending = 1;
            request_index_restart(&viewer);
        }
        if (restart_pending && index_task_finished(&viewer, &task)) {
            if (task.started) pthread_join(task.thread, NULL);
            discard_task_graphs(&task);
            reset_viewer_run(&viewer);
            indexing_started = 0;
            restart_pending = 0;
        }
    }

    set_max_speed(&viewer);
    set_pause(&viewer, 0);
    if (task.started) pthread_join(task.thread, NULL);
    CloseWindow();
    if (task.graphs && !restart_pending && (!screenshot_path || graph_path)) {
        char default_graph_path[256];
        if (!graph_path) {
            snprintf(default_graph_path, sizeof(default_graph_path),
                     "graphs/stitchedVisualizer_R%d_L%d_a%.2f_#%d.bin",
                     R, L, alpha, dataset_view.num_vectors);
            graph_path = default_graph_path;
        }
        writeGraphs(task.graphs, task.graph_count, (char *)graph_path);
    }
    int graph_owned_points = task.graphs ? dataset_view.num_vectors : 0;
    discard_task_graphs(&task);
    fclose(results);
    if (viewer.trace_file) fclose(viewer.trace_file);
    destroy_viewer(&viewer);
    free_dataset_view(&dataset_view, is_subset);

    free_loaded_dataset(loaded, graph_owned_points);
    return 0;
}
