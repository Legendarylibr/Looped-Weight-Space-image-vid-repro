CXX    ?= g++
CXXFLAGS ?= -O2 -std=c++17
PY      ?= python3

.PHONY: all weights video png clean

all: looped_demo

# regenerate src/weights.h from the analytic weight writing (write_weights.py)
weights: src/weights.h

src/weights.h: write_weights.py weights/maze.json weights/maze.npz
	$(PY) write_weights.py --header

looped_demo: src/main.cpp src/weights.h
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@

video: looped_demo maze.txt
	./looped_demo maze.txt

png: video
	@test -f maze_solved.png && echo "maze_solved.png written"

clean:
	rm -f looped_demo maze_wave.mp4 maze_solved.png