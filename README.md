## Καραγιάννη Θωμάς sdi1800064@di.uoa.gr - 1115201800064
## Μαυραΐδης Κωνσταντίνος sdi0700101@di.uoa.gr - 1115200700101

# Description

This is  program for finding the KNN neighbours of a vector file. The program takes a number of multi-dimentional vectors ( 10.000 vectors with 100 dimentions in the dummy files ) and creates an optimized graph. 
The program then can take some querie points, not listed in the graph, and find their K Nearest Neighbours. It then checks the recall based on the groundtruth file. The Version 1 is using a single thread and the points it can handle, both data points and query points, do not contain filters.
Version 2 can handle points with filters, and Version 3 builds upon version 2 adding multithreaded functionallity.

You can use two methods for creating the graphs in Version 2/3, Filtered Vamana and Stitched Vamana. 

You can see our detailed report, including algorithm explainations, times and optimization strateges, in the Project Analysis PDF.

The team used Github Actions to test in each Push/PR

Find datasets in [[https://transactional.blog/sigmod-contest/2024]]


# Execute

## Installation of test Framework
To install the check library run
```sudo apt-get install check```


## Executables
To create the test executable run
```make test```

To create the recall programm for Filter Vamana  run
``` make recallf ```

To create the Filtered Vamana executable that creates the Filtered Vamana Graphs run
```make createFilteredVamana```

To create the Recall program for the Stitched Vamana run
``` make recallst ```

To create the Stitched Vamana executable that creates the Stitched Vamana Graphs run
``` make stitched ```

## Run

### create filtered Vamana
In order to run the create for  Filtered Vamana sample command
```./createFilteredVamana -b contest-data-release-1m.bin --graph filteredVamana1mParallel4ThreadsL120R60Testdsa -L 120 -a 1.2 -R 60 -t 3```

### Recall
In order to run the Recall program of Filter Vamana run(sample command)
#### ex:
```./recallFilteredVamana -b contest-data-release-1m.bin -q contest-queries-release-1m.bin --graph filteredVamana1mParallel4Threads -g neighbors1m.ivecs -R 60 -a 1.2 -L 120 -k 100 -t 4```


### create stiched  Vamana
In order to run the create for  Stiched Vamana sample command
```./stitchedVamana -b contest-data-release-1m.bin -a 1.2 -R 60 -L 120 -t 4```


Similarly, to run the Recall program of Stitched Vamana run sample command
#### ex:
```./recallStitchedVamana -b testSets/dummy-data.bin -q testSets/dummy-queries.bin -g testSets/groundtruth.ivecs --graph stitchedGraph -R 30 -a 1.3 -k 100 -L 200 -t 4```

You need to use the following flags:

```-b <base_file_location>```

```-q <query_file_location>```

```-g <groundtruth_file_location>```

```--graph <graph_file_location>```

```-a alpha``` float

```-L Lamda``` integer

```-R R``` integer

```-k k``` integer

The arguments a and R are mandatory in case the graph file doesnt exist. In this case the program will create the graph(s) needed and save the graph(s) on this path ```<graph_file_location_R<r>.bin```

### Graph Creation
#### Stitched Graphs
To create the Sticthed Graphs you can either use the ```recallStitchedVamana``` executable or the ```stitchedVamana``` one.

To run the ```stitchedVamana``` you need to use the following arguments:

```-b <base_file_location>```

```-a alpha``` float

```-L Lamda``` integer

```-R R``` integer

In this case the graph will be stored in a file named __stitchedGraph_R<r>.bin__ 

#### Filtered Graph
The Filtered graph can be created by running the ```recallFilteredVamana``` executable.


## Live 3D Vamana Visualizer

The visualizer runs the Project 3 stitched Vamana indexer and displays its live search, robust-prune, and edge-update events in a native C window. It reduces each input vector to 3D with PCA over up to 4,096 evenly-spaced dataset rows (all rows for smaller runs). The first three principal components and their explained-variance percentages are shown in the window. PCA preserves the strongest variance directions; a 3D view cannot preserve every distance from the original vector dimensions. Every outgoing edge between displayed points is drawn continuously, not only for the selected point. Nodes are spheres colored by outgoing degree (blue = few links, red = many); select a sphere to inspect its category and outgoing links. Large datasets show a deterministic point sample of up to 18,000 points, with edges among the displayed sample.

### Requirements

Install a C compiler, pthreads, and Raylib development files. The build uses `pkg-config raylib` when the package provides its metadata; it also supports the standard `/usr/local` Raylib install built from upstream source.

For Ubuntu or WSL, the following installs the build tools and Raylib's Linux graphics dependencies, then builds and installs Raylib 5.5:

```sh
sudo apt update
sudo apt install -y build-essential git pkg-config libasound2-dev libx11-dev libxrandr-dev libxi-dev libgl1-mesa-dev libglu1-mesa-dev libxcursor-dev libxinerama-dev
git clone --depth 1 --branch 5.5 https://github.com/raysan5/raylib.git ~/raylib
make -C ~/raylib/src PLATFORM=PLATFORM_DESKTOP
sudo make -C ~/raylib/src install
sudo ldconfig
```

Raylib is also available as `libraylib-dev` in some distribution releases. If it is available for your release, installing that package together with `pkg-config` and `build-essential` is sufficient. See the [official Raylib Linux guide](https://github.com/raysan5/raylib/wiki/Working-on-GNU-Linux) for other platforms and package names.

### Build and run

```sh
make visualize
./vamanaVisualizer -b testSets/dummy-data.bin --max-points 500 --seed 42 -L 100 -R 30 -a 1.2 -t 1
```

The command indexes a small, repeatable 500-point slice of the bundled 10,000-point dummy dataset so its full graph is easy to inspect. The window starts indexing at a deliberately slow pace. Left-click and drag the graph to orbit (right-drag also works); use the wheel to zoom and click a sphere without dragging to inspect it. Scroll over the connection list to browse every outgoing edge for the selected point. The control panel has Restart, Pause/Resume, Step, Slower, Faster, Max speed, KNN links, Categories, and Focus controls. Restart cancels the current indexing run, clears its partial graph, and starts the same dataset and parameters from the beginning. Focus is on by default: while greedy search or robust prune is active, it dims unrelated points and links to emphasize the current step. Turn Focus off with the button or `H` to return to the undimmed graph. The start point is marked gold, greedy-search expansions cyan, visited points orange, prune candidates violet, rejected candidates red, and alpha-coverage witnesses purple. Keyboard shortcuts are Space (pause/resume), N (one step), `+`/`-` (change pace), M (maximum speed), F (follow the current point), K (toggle exact-neighbor links), C (switch between degree heat and category colors), H (toggle step focus), and Left/Right (select another visible point).

For a category-free standard `.fvecs` dataset, add `--fvecs`. The loader reads each record's dimension (3 to 256) and all of its float coordinates, then puts every vector in one synthetic category so the stitched indexer can build a single graph. Project 1's SIFT-small 128D base dataset is included at `testSets/siftsmall/siftsmall_base.fvecs`:

```sh
./vamanaVisualizer -b testSets/siftsmall/siftsmall_base.fvecs --fvecs --max-points 500 --seed 42 -L 100 -R 30 -a 1.2 -t 1
```

The existing project `.bin` format remains supported without `--fvecs`; it stores category and timestamp values alongside each 100-dimensional vector. Both the Vamana distance calculations and the visualizer's PCA and exact-KNN overlays use the full input dimension, including SIFT's 128 dimensions.

The graph is drawn in gray, selected-point Vamana links in cyan, exact same-category nearest neighbors in gold, and greedy-search visits as orange rings. Search visits are markers rather than edges because Vamana evaluates a candidate without necessarily traversing a direct edge to it. During robust prune, a rejected candidate is highlighted red and its alpha-coverage witness purple. Sphere colors default to outgoing-degree heat (blue for few links through red for many); switch to category colors to inspect category structure in the PCA layout. The selected-point panel lists the exact nearest IDs and reports two separate overlaps: how many exact neighbors are present in the current Vamana graph, and how many remain neighbors in the PCA 3D projection. Exact KNN calculations run on a background worker; use manual selection during indexing, or let indexing finish while following the current point.

The edge renderer caches its batched graph-line snapshot and rebuilds it only after graph changes; GPU work does not hold the indexer's graph lock. Sphere detail decreases as the displayed sample grows to keep large views responsive; the window also shows its current FPS and the number of displayed edge directions.

The arguments are the same Vamana parameters used by the other executables: `-b` for the base dataset, `-L` for greedy-search width, `-R` for the maximum degree, `-a` for alpha, and `-t` for worker threads. Stitched indexing uses `R / 2` per category graph, as the existing `stitchedVamana` executable does. The completed graph is saved under `graphs/stitchedVisualizer_...bin`; pass `--graph <path>` to choose another output path. Increase `--max-points` to index and render more of the dataset; `--trace visualizer-events.csv` writes the event stream for inspection.

To build with debug symbols and no optimization:

```sh
make visualize-debug
./vamanaVisualizer-debug -b testSets/dummy-data.bin -L 80 -R 24 -a 1.2 -t 1 --max-points 800 --seed 42 --trace visualizer-events.csv
```


# Cleaning

To clean the object files run
```make clean```
