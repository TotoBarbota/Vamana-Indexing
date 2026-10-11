#ifndef threadFunctions_h
#define threadFunctions_h

#include <stdio.h>
#include "graph.h"

void* thread_function_vamana_indexing(void* args);
Graph* threadStitchedVamanaIndexing(DatasetInfo* dataset, int L_small, float a, int R_small, int numOfThreads, FILE* resultFile);
Graph* threadStitchedVamanaIndexing_observed(DatasetInfo* dataset, int L_small, float a, int R_small, int numOfThreads, FILE* resultFile, GraphObserver *observer);

#endif
