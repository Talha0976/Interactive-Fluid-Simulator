# Multimodal Ink Fluid Simulator

An interactive 2D ink-in-water simulator that you can stir with your **hand (webcam)** or your **mouse**.
Built in C++ with OpenGL (GLUT) and OpenCV.

## Features
- Real-time Stable Fluids solver (velocity, pressure projection, advection) on a 128x128 grid
- Touchless input: Farneback optical flow from the webcam is converted into fluid velocity and ink
- Optional face filter and skin filter so only your hands stir the fluid
- Mouse input as a second input mode
- Clickable control panel: sliders (brush size, mouse force, camera gain, motion threshold, fade speed), color modes (Rainbow, Fire, Ice) and buttons
- Live performance graph: frame time against the 16.6 ms budget, CPU and GPU utilization
- Keyboard shortcuts for everything in the panel

## Keyboard shortcuts
| Key | Action |
|---|---|
| `c` / `d` | Clear / demo mode |
| `m` / `n` / `p` | Camera on-off / next camera / preview |
| `f` / `k` | Face filter / skin filter |
| `1` `2` `3` | Rainbow / Fire / Ice |
| `+` `-` | Brush size |
| `[` `]` | Mouse force |
| `,` `.` | Camera gain |
| `v` `b` | Motion threshold |
| `z` `x` | Fade speed |
| `h` / `g` | Info text / performance graph |
| `Esc` | Exit |

## Requirements
- Windows 10 or 11, Visual Studio 2022 (C++ desktop workload)
- OpenCV 4.x
- freeglut (or GLUT) for Windows
- A webcam (the app also works with the mouse only)

## Build
1. Create a Visual Studio C++ console project and add `main.cpp`.
2. Add the OpenCV and GLUT include and library directories.
3. Link `opencv_world4xx.lib` (Release) or `opencv_world4xxd.lib` (Debug), `freeglut.lib`, `opengl32.lib`, `glu32.lib`.
4. Build in **Release x64** for full speed.
5. Copy `haarcascade_frontalface_default.xml` (from `opencv/build/etc/haarcascades`) next to the executable to enable the face filter.

## How it works
1. A camera thread captures frames, mirrors them and computes optical flow on a 160x120 image.
2. The flow field is masked (face and skin filters) and thresholded.
3. The main thread adds the flow to the fluid velocity field and injects colored ink where motion happens.
4. The solver diffuses, projects and advects velocity and ink every frame, then fades the ink.

## Project structure
```
source.cpp      simulator, camera thread, control panel, performance graph
README.md
.gitignore
```

## Author
Muhammad Talha Kashif
