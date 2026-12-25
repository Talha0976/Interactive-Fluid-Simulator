#define NOMINMAX
#include<opencv2/opencv.hpp>
#include<opencv2/core/utils/logger.hpp>
#include<windows.h>
#include<GL/gl.h>
#include<GL/glu.h>
#include<GL/glut.h>
#include<cmath>
#include<cstdio>
#include<cstdlib>
#include<cstring>
#include<vector>
#include<thread>
#include<mutex>
#include<atomic>
#include<chrono>

#define PI 3.14159265358979323846f

const int N = 128;
const int SZ = (N + 2) * (N + 2);
const int PANEL_W = 300;
const int MIN_W = 900;
const int MIN_H = 730;
const int INIT_W = 1068;
const int INIT_H = 768;
const float REF = 768.0f;
const int ITER = 16;
const float DT = 0.1f;
const int FW = 160;
const int FH = 120;
const int PW = 128;
#define IX(i, j) ((i) + (N + 2) * (j))

float u[SZ], v[SZ], u0[SZ], v0[SZ];
float dR[SZ], dG[SZ], dB[SZ], d0[SZ];
unsigned char pixels[N * N * 3];
GLuint tex, texCam;

int winW = INIT_W, winH = INIT_H;
bool dragging = false;
bool demo = false;
bool camEnabled = true;
bool showPreview = true;
bool showHud = true;
bool showGuide = true;
int lastX = 0, lastY = 0;
float hue = 0.0f;
float demoT = 0.0f;
float brushF = 5.0f;
float force = 0.012f;
float camGain = 0.06f;
float camThresh = 1.2f;
float fadeVal = 0.002f;
int colorMode = 0;
int fps = 0, frames = 0, fpsStamp = 0;
int activeSlider = -1;
int hoverBtn = -1;
int hoverSlider = -1;
int curCursor = GLUT_CURSOR_LEFT_ARROW;
bool debugInfo = false;
int dbgX = 0, dbgY = 0;

void syncSize()
{
	int w = glutGet(GLUT_WINDOW_WIDTH);
	int h = glutGet(GLUT_WINDOW_HEIGHT);
	if (w > 0) winW = w;
	if (h > 0) winH = h;
}

std::thread camThread;
std::mutex camMutex;
std::atomic<bool> camStop(false);
std::atomic<bool> camSwitch(false);
std::atomic<bool> faceFilter(true);
std::atomic<bool> skinFilter(false);
std::atomic<int> camState(0);
std::atomic<int> camIndex(-1);
std::atomic<int> faceState(0);
std::atomic<float> camBrightness(0.0f);
float flowU[FW * FH], flowV[FW * FH];
unsigned char flowMask[FW * FH];
unsigned char previewPix[PW * PW * 3];
int flowSeq = 0;
int seenSeq = 0;

FILE* logFile = nullptr;
double logStartMs = 0.0;
double lastFrameT0 = 0.0;
double simMs = 0.0;

double nowMs()
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char* scenarioName()
{
	if (demo) return "demo";
	if (camEnabled && camState == 1) {
		if (faceFilter || skinFilter) return "camera+filters";
		return "camera";
	}
	return "mouse";
}

void stopLog()
{
	if (logFile) {
		fclose(logFile);
		logFile = nullptr;
	}
}

void startLog()
{
	char name[64];
	snprintf(name, sizeof(name), "inkflow_log_%d.csv", glutGet(GLUT_ELAPSED_TIME) / 1000);
	if (fopen_s(&logFile, name, "w") != 0) {
		logFile = nullptr;
		return;
	}
	fprintf(logFile, "time_s,frame_ms,sim_ms,render_ms,scenario\n");
	logStartMs = nowMs();
	lastFrameT0 = 0.0;
}

float clampf(float x, float a, float b)
{
	if (x < a) return a;
	if (x > b) return b;
	return x;
}

void hsvToRgb(float h, float& r, float& g, float& b)
{
	h = h - floorf(h);
	float scaled = h * 6.0f;
	int k = (int)floorf(scaled) % 6;
	float f = scaled - floorf(scaled);
	float q = 1.0f - f;
	switch (k) {
	case 0: r = 1.0f; g = f;    b = 0.0f; break;
	case 1: r = q;    g = 1.0f; b = 0.0f; break;
	case 2: r = 0.0f; g = 1.0f; b = f;    break;
	case 3: r = 0.0f; g = q;    b = 1.0f; break;
	case 4: r = f;    g = 0.0f; b = 1.0f; break;
	default: r = 1.0f; g = 0.0f; b = q;   break;
	}
}

void gradient(const float stops[][3], int n, float t, float& r, float& g, float& b)
{
	t = clampf(t, 0.0f, 1.0f);
	float pos = t * (float)(n - 1);
	int i = (int)pos;
	if (i > n - 2) i = n - 2;
	float f = pos - (float)i;
	r = stops[i][0] + (stops[i + 1][0] - stops[i][0]) * f;
	g = stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f;
	b = stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f;
}

float pingPong(float t)
{
	t = t - floorf(t);
	return (t < 0.5f) ? t * 2.0f : (1.0f - t) * 2.0f;
}

void inkColorMode(int mode, float t, float& r, float& g, float& b)
{
	static const float fire[4][3] = { { 0.75f, 0.05f, 0.00f }, { 1.00f, 0.30f, 0.00f }, { 1.00f, 0.65f, 0.00f }, { 1.00f, 0.95f, 0.35f } };
	static const float ice[4][3] = { { 0.05f, 0.15f, 0.75f }, { 0.00f, 0.50f, 1.00f }, { 0.20f, 0.85f, 1.00f }, { 0.85f, 1.00f, 1.00f } };
	static const float safe[5][3] = { { 0.00f, 0.45f, 0.70f }, { 0.90f, 0.62f, 0.00f }, { 0.34f, 0.71f, 0.91f }, { 0.94f, 0.89f, 0.26f }, { 0.00f, 0.45f, 0.70f } };

	if (mode == 1) {
		gradient(fire, 4, pingPong(t), r, g, b);
	}
	else if (mode == 2) {
		gradient(ice, 4, pingPong(t), r, g, b);
	}
	else if (mode == 3) {
		gradient(safe, 5, t - floorf(t), r, g, b);
	}
	else {
		hsvToRgb(t, r, g, b);
	}
}

void getInkColor(float t, float& r, float& g, float& b)
{
	inkColorMode(colorMode, t, r, g, b);
}

int getBrush()
{
	int b = (int)(brushF + 0.5f);
	if (b < 1) b = 1;
	if (b > 20) b = 20;
	return b;
}

void setBnd(int b, float* x)
{
	for (int i = 1; i <= N; i++) {
		x[IX(0, i)] = (b == 1) ? -x[IX(1, i)] : x[IX(1, i)];
		x[IX(N + 1, i)] = (b == 1) ? -x[IX(N, i)] : x[IX(N, i)];
		x[IX(i, 0)] = (b == 2) ? -x[IX(i, 1)] : x[IX(i, 1)];
		x[IX(i, N + 1)] = (b == 2) ? -x[IX(i, N)] : x[IX(i, N)];
	}
	x[IX(0, 0)] = 0.5f * (x[IX(1, 0)] + x[IX(0, 1)]);
	x[IX(0, N + 1)] = 0.5f * (x[IX(1, N + 1)] + x[IX(0, N)]);
	x[IX(N + 1, 0)] = 0.5f * (x[IX(N, 0)] + x[IX(N + 1, 1)]);
	x[IX(N + 1, N + 1)] = 0.5f * (x[IX(N, N + 1)] + x[IX(N + 1, N)]);
}

void linSolve(int b, float* x, float* x0, float a, float c)
{
	for (int k = 0; k < ITER; k++) {
		for (int j = 1; j <= N; j++) {
			for (int i = 1; i <= N; i++) {
				x[IX(i, j)] = (x0[IX(i, j)] + a * (x[IX(i - 1, j)] + x[IX(i + 1, j)] + x[IX(i, j - 1)] + x[IX(i, j + 1)])) / c;
			}
		}
		setBnd(b, x);
	}
}

void advect(int b, float* d, float* dPrev, float* uu, float* vv)
{
	float dt0 = DT * N;
	for (int j = 1; j <= N; j++) {
		for (int i = 1; i <= N; i++) {
			float x = i - dt0 * uu[IX(i, j)];
			float y = j - dt0 * vv[IX(i, j)];
			if (x < 0.5f) x = 0.5f;
			if (x > N + 0.5f) x = N + 0.5f;
			if (y < 0.5f) y = 0.5f;
			if (y > N + 0.5f) y = N + 0.5f;
			int i0 = (int)x;
			int i1 = i0 + 1;
			int j0 = (int)y;
			int j1 = j0 + 1;
			float s1 = x - i0;
			float s0 = 1.0f - s1;
			float t1 = y - j0;
			float t0 = 1.0f - t1;
			d[IX(i, j)] = s0 * (t0 * dPrev[IX(i0, j0)] + t1 * dPrev[IX(i0, j1)])
				+ s1 * (t0 * dPrev[IX(i1, j0)] + t1 * dPrev[IX(i1, j1)]);
		}
	}
	setBnd(b, d);
}

void project(float* uu, float* vv, float* p, float* div)
{
	float h = 1.0f / N;
	for (int j = 1; j <= N; j++) {
		for (int i = 1; i <= N; i++) {
			div[IX(i, j)] = -0.5f * h * (uu[IX(i + 1, j)] - uu[IX(i - 1, j)] + vv[IX(i, j + 1)] - vv[IX(i, j - 1)]);
			p[IX(i, j)] = 0.0f;
		}
	}
	setBnd(0, div);
	setBnd(0, p);
	linSolve(0, p, div, 1.0f, 4.0f);
	for (int j = 1; j <= N; j++) {
		for (int i = 1; i <= N; i++) {
			uu[IX(i, j)] -= 0.5f * (p[IX(i + 1, j)] - p[IX(i - 1, j)]) / h;
			vv[IX(i, j)] -= 0.5f * (p[IX(i, j + 1)] - p[IX(i, j - 1)]) / h;
		}
	}
	setBnd(1, uu);
	setBnd(2, vv);
}

void velStep()
{
	project(u, v, u0, v0);
	memcpy(u0, u, sizeof(u));
	memcpy(v0, v, sizeof(v));
	advect(1, u, u0, u0, v0);
	advect(2, v, v0, u0, v0);
	project(u, v, u0, v0);
}

void advectDens(float* d)
{
	memcpy(d0, d, sizeof(dR));
	advect(0, d, d0, u, v);
}

void clearAll()
{
	memset(u, 0, sizeof(u));
	memset(v, 0, sizeof(v));
	memset(u0, 0, sizeof(u0));
	memset(v0, 0, sizeof(v0));
	memset(dR, 0, sizeof(dR));
	memset(dG, 0, sizeof(dG));
	memset(dB, 0, sizeof(dB));
}

void addSplat(float cx, float cy, float vx, float vy, float r, float g, float b)
{
	int brush = getBrush();
	int ic = (int)cx;
	int jc = (int)cy;
	float sigma2 = brush * brush * 0.5f;
	for (int j = jc - brush * 2; j <= jc + brush * 2; j++) {
		for (int i = ic - brush * 2; i <= ic + brush * 2; i++) {
			if (i < 1 || i > N || j < 1 || j > N) continue;
			float dx = i - cx;
			float dy = j - cy;
			float w = expf(-(dx * dx + dy * dy) / sigma2);
			dR[IX(i, j)] += r * w * 0.6f;
			dG[IX(i, j)] += g * w * 0.6f;
			dB[IX(i, j)] += b * w * 0.6f;
			u[IX(i, j)] += vx * w;
			v[IX(i, j)] += vy * w;
		}
	}
}

bool openIndex(cv::VideoCapture& cap, int idx)
{
	int apis[2] = { cv::CAP_MSMF, cv::CAP_ANY };
	int apiCount = (idx == 0) ? 2 : 1;
	for (int a = 0; a < apiCount && !camStop; a++) {
		for (int hw = 0; hw < 2 && !camStop; hw++) {
			if (hw == 0) {
				std::vector<int> params = { cv::CAP_PROP_HW_ACCELERATION, cv::VIDEO_ACCELERATION_NONE };
				cap.open(idx, apis[a], params);
			}
			else {
				cap.open(idx, apis[a]);
			}
			if (!cap.isOpened()) continue;

			cv::Mat test;
			for (int i = 0; i < 20 && !camStop; i++) {
				cap >> test;
				if (!test.empty()) return true;
				std::this_thread::sleep_for(std::chrono::milliseconds(30));
			}
			cap.release();
		}
	}
	return false;
}

bool measureBrightness(cv::VideoCapture& cap, double& result)
{
	cv::Mat f, g;
	double sum = 0.0;
	int n = 0;
	for (int i = 0; i < 25 && !camStop; i++) {
		cap >> f;
		if (!f.empty() && i >= 5) {
			cv::cvtColor(f, g, cv::COLOR_BGR2GRAY);
			sum += cv::mean(g)[0];
			n++;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(30));
	}
	if (n == 0) return false;
	result = sum / n;
	return true;
}

void cameraThread()
{
	cv::CascadeClassifier faceCascade;
	const char* cascadePaths[3] = {
		"C:/opencv/build/etc/haarcascades/haarcascade_frontalface_default.xml",
		"C:/opencv/sources/data/haarcascades/haarcascade_frontalface_default.xml",
		"haarcascade_frontalface_default.xml"
	};
	bool cascadeOk = false;
	for (int i = 0; i < 3 && !cascadeOk; i++) {
		cascadeOk = faceCascade.load(cascadePaths[i]);
	}
	faceState = cascadeOk ? 1 : 2;

	cv::VideoCapture cap;
	int best = -1;
	double bestB = -1.0;

	for (int idx = 0; idx < 3 && !camStop; idx++) {
		if (openIndex(cap, idx)) {
			double b = 0.0;
			if (measureBrightness(cap, b) && b > bestB) {
				bestB = b;
				best = idx;
			}
			cap.release();
		}
	}

	if (camStop) return;
	if (best < 0 || !openIndex(cap, best)) {
		camState = 2;
		return;
	}

	int cur = best;
	camIndex = cur;
	camState = 1;

	cv::Mat frame, gray, smallGray, prevGray, flow, prevColor, rgb;
	std::vector<cv::Rect> faces;
	int frameNo = 0;
	int missCount = 0;
	int fails = 0;

	while (!camStop) {
		if (camSwitch) {
			camSwitch = false;
			camState = 0;
			cap.release();
			prevGray.release();

			int next = (cur + 1) % 3;
			bool ok = false;
			for (int t = 0; t < 3 && !ok && !camStop; t++) {
				if (openIndex(cap, next)) {
					cur = next;
					ok = true;
				}
				else {
					next = (next + 1) % 3;
				}
			}
			if (!ok) {
				camState = 2;
				return;
			}
			camIndex = cur;
			camState = 1;
			continue;
		}

		cap >> frame;
		if (frame.empty()) {
			fails++;
			if (fails > 100) {
				camState = 2;
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
			continue;
		}
		fails = 0;

		cv::flip(frame, frame, 1);
		cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
		cv::resize(gray, smallGray, cv::Size(FW, FH));
		camBrightness = (float)cv::mean(gray)[0];

		cv::resize(frame, prevColor, cv::Size(PW, PW));
		cv::cvtColor(prevColor, rgb, cv::COLOR_BGR2RGB);

		if (!prevGray.empty()) {
			cv::calcOpticalFlowFarneback(prevGray, smallGray, flow, 0.5, 3, 15, 3, 5, 1.2, 0);

			cv::Mat mask(FH, FW, CV_8U, cv::Scalar(255));

			if (faceFilter && cascadeOk) {
				if (frameNo % 4 == 0) {
					cv::Mat det;
					cv::resize(gray, det, cv::Size(320, 240));
					cv::equalizeHist(det, det);
					std::vector<cv::Rect> found;
					faceCascade.detectMultiScale(det, found, 1.1, 4, 0, cv::Size(40, 40));
					if (!found.empty()) {
						faces = found;
						missCount = 0;
					}
					else {
						missCount++;
						if (missCount > 3) faces.clear();
					}
				}
				for (size_t i = 0; i < faces.size(); i++) {
					cv::Rect r = faces[i];
					int cx = r.x + r.width / 2;
					int w = (int)(r.width * 1.7f);
					int x0 = cx - w / 2;
					int y0 = r.y - (int)(r.height * 0.4f);
					int h = (int)(r.height * 2.4f);
					cv::Rect box(x0 / 2, y0 / 2, w / 2, h / 2);
					box &= cv::Rect(0, 0, FW, FH);
					if (box.area() > 0) {
						cv::Mat roi = mask(box);
						roi.setTo(0);
					}
				}
			}

			if (skinFilter) {
				cv::Mat smallColor, ycc, skin;
				cv::resize(frame, smallColor, cv::Size(FW, FH));
				cv::cvtColor(smallColor, ycc, cv::COLOR_BGR2YCrCb);
				cv::inRange(ycc, cv::Scalar(0, 133, 77), cv::Scalar(255, 173, 127), skin);
				cv::dilate(skin, skin, cv::Mat(), cv::Point(-1, -1), 2);
				cv::bitwise_and(mask, skin, mask);
			}

			std::lock_guard<std::mutex> lock(camMutex);
			for (int y = 0; y < FH; y++) {
				for (int x = 0; x < FW; x++) {
					cv::Point2f f = flow.at<cv::Point2f>(y, x);
					flowU[y * FW + x] = f.x;
					flowV[y * FW + x] = f.y;
					flowMask[y * FW + x] = mask.at<unsigned char>(y, x);
				}
			}
			memcpy(previewPix, rgb.data, PW * PW * 3);
			flowSeq++;
		}
		else {
			std::lock_guard<std::mutex> lock(camMutex);
			memcpy(previewPix, rgb.data, PW * PW * 3);
		}

		prevGray = smallGray.clone();
		frameNo++;
	}

	cap.release();
}

void shutdownCamera()
{
	camStop = true;
	if (camThread.joinable()) camThread.join();
}

void quitApp()
{
	stopLog();
	shutdownCamera();
	exit(0);
}

void applyCameraFlow()
{
	if (!camEnabled || camState != 1) return;

	std::lock_guard<std::mutex> lock(camMutex);
	if (flowSeq == seenSeq) return;
	seenSeq = flowSeq;

	for (int j = 1; j <= N; j++) {
		int fy = (int)((N - j + 0.5f) * FH / (float)N);
		if (fy < 0) fy = 0;
		if (fy > FH - 1) fy = FH - 1;

		for (int i = 1; i <= N; i++) {
			int fx = (int)((i - 0.5f) * FW / (float)N);
			if (fx < 0) fx = 0;
			if (fx > FW - 1) fx = FW - 1;

			if (flowMask[fy * FW + fx] == 0) continue;

			float fu = flowU[fy * FW + fx];
			float fv = flowV[fy * FW + fx];
			float mag = sqrtf(fu * fu + fv * fv);
			if (mag < camThresh) continue;

			if (mag > 8.0f) {
				float s = 8.0f / mag;
				fu *= s;
				fv *= s;
				mag = 8.0f;
			}

			int k = IX(i, j);
			u[k] += fu * camGain;
			v[k] += -fv * camGain;

			float r, g, b;
			getInkColor(hue + 0.25f * (float)i / N, r, g, b);
			float amt = fminf(1.0f, mag * 0.12f) * 0.5f;
			dR[k] += r * amt;
			dG[k] += g * amt;
			dB[k] += b * amt;
		}
	}
	hue += 0.002f;
}

struct Rect {
	int x, y, w, h;
};

enum BtnId {
	B_RAINBOW, B_FIRE, B_ICE, B_SAFE,
	B_DEMO, B_CAMERA, B_FACE, B_SKIN, B_PREVIEW, B_HUD, B_NEXTCAM, B_CLEAR, B_RESET, B_HELP,
	B_COUNT
};

struct Button {
	const char* label;
	const char* tip;
	bool toggle;
};

Button buttons[B_COUNT] = {
	{ "Rainbow", "Full-spectrum colors that slowly cycle as you stir the ink. (key 1)", false },
	{ "Fire", "Warm red, orange and yellow ink. (key 2)", false },
	{ "Ice", "Cool blue and cyan ink. (key 3)", false },
	{ "Color-safe", "Blue, orange and yellow palette that stays easy to tell apart for color-blind users. (key 4)", false },
	{ "Demo", "Two emitters paint by themselves, so the fluid can be shown without any input. (key d)", true },
	{ "Camera", "Let hand movement in front of the webcam stir the fluid. (key m)", true },
	{ "Face filter", "Ignore movement around your face so that only your hands stir the ink. (key f)", true },
	{ "Skin filter", "React only to skin-colored areas. Useful if clothes or the background move. (key k)", true },
	{ "Preview", "Show the small live camera view in the corner. (key p)", true },
	{ "HUD", "Show or hide the information text on the canvas. (key h)", true },
	{ "Next camera", "Switch to the next camera if the picture is dark or wrong. (key n)", false },
	{ "Clear", "Wipe all the ink from the canvas. (key c or right click)", false },
	{ "Reset", "Restore the default slider values and the rainbow color mode.", false },
	{ "Help", "Show the welcome guide again. (key g)", true }
};

struct Slider {
	const char* label;
	float* val;
	float mn;
	float mx;
	const char* fmt;
	bool isInt;
	const char* tip;
};

Slider sliders[5] = {
	{ "Brush size", &brushF, 1.0f, 20.0f, "%.0f", true, "How wide the ink brush is. (keys + and -)" },
	{ "Mouse force", &force, 0.003f, 0.05f, "%.3f", false, "How hard the mouse pushes the fluid. (keys [ and ])" },
	{ "Camera gain", &camGain, 0.01f, 0.2f, "%.3f", false, "How strongly hand movement stirs the fluid. (keys , and .)" },
	{ "Motion threshold", &camThresh, 0.3f, 6.0f, "%.1f", false, "Slow movement below this speed is ignored. (keys v and b)" },
	{ "Ink fade", &fadeVal, 0.0005f, 0.02f, "%.4f", false, "How fast the ink disappears. Higher means faster fading." }
};

const int SL_X = 14;
const int SL_W = 272;
const int SL_TOP = 198;
const int SL_STEP = 46;

Rect btnRect[B_COUNT];

void initLayout()
{
	for (int i = 0; i < 4; i++) {
		btnRect[B_RAINBOW + i] = { 14 + (i % 2) * 140, 88 + (i / 2) * 44, 132, 36 };
	}
	for (int k = 0; k < 10; k++) {
		btnRect[B_DEMO + k] = { 14 + (k % 2) * 140, 458 + (k / 2) * 38, 132, 30 };
	}
}

void resetSettings()
{
	brushF = 5.0f;
	force = 0.012f;
	camGain = 0.06f;
	camThresh = 1.2f;
	fadeVal = 0.002f;
	colorMode = 0;
}

bool buttonOn(int id)
{
	switch (id) {
	case B_RAINBOW: return colorMode == 0;
	case B_FIRE: return colorMode == 1;
	case B_ICE: return colorMode == 2;
	case B_SAFE: return colorMode == 3;
	case B_DEMO: return demo;
	case B_CAMERA: return camEnabled;
	case B_FACE: return faceFilter;
	case B_SKIN: return skinFilter;
	case B_PREVIEW: return showPreview;
	case B_HUD: return showHud;
	case B_HELP: return showGuide;
	}
	return false;
}

void pressButton(int id)
{
	switch (id) {
	case B_RAINBOW: colorMode = 0; break;
	case B_FIRE: colorMode = 1; break;
	case B_ICE: colorMode = 2; break;
	case B_SAFE: colorMode = 3; break;
	case B_DEMO: demo = !demo; break;
	case B_CAMERA: camEnabled = !camEnabled; break;
	case B_FACE: faceFilter = !faceFilter; break;
	case B_SKIN: skinFilter = !skinFilter; break;
	case B_PREVIEW: showPreview = !showPreview; break;
	case B_HUD: showHud = !showHud; break;
	case B_NEXTCAM: camSwitch = true; break;
	case B_CLEAR: clearAll(); break;
	case B_RESET: resetSettings(); break;
	case B_HELP: showGuide = !showGuide; break;
	}
}

int hitButton(int px, int py)
{
	for (int i = 0; i < B_COUNT; i++) {
		const Rect& r = btnRect[i];
		if (px >= r.x && px < r.x + r.w && py >= r.y && py < r.y + r.h) return i;
	}
	return -1;
}

int hitSlider(int px, int py)
{
	for (int i = 0; i < 5; i++) {
		int top = SL_TOP + i * SL_STEP;
		if (px >= SL_X - 10 && px <= SL_X + SL_W + 10 && py >= top && py <= top + 44) return i;
	}
	return -1;
}

void setSliderFromMouse(int i, int mx)
{
	Slider& s = sliders[i];
	float local = (float)(mx - (winW - PANEL_W));
	float t = clampf((local - (float)SL_X) / (float)SL_W, 0.0f, 1.0f);
	float val = s.mn + t * (s.mx - s.mn);
	if (s.isInt) val = floorf(val + 0.5f);
	*s.val = val;
}

const char* currentTip()
{
	if (activeSlider >= 0) return sliders[activeSlider].tip;
	if (hoverBtn >= 0) return buttons[hoverBtn].tip;
	if (hoverSlider >= 0) return sliders[hoverSlider].tip;
	return "Hover over a control to see what it does.";
}

void fillRect(float x, float top, float w, float h)
{
	float y0 = (float)winH - top - h;
	glBegin(GL_QUADS);
	glVertex2f(x, y0);
	glVertex2f(x + w, y0);
	glVertex2f(x + w, y0 + h);
	glVertex2f(x, y0 + h);
	glEnd();
}

void strokeRect(float x, float top, float w, float h)
{
	float y0 = (float)winH - top - h;
	glBegin(GL_LINE_LOOP);
	glVertex2f(x, y0);
	glVertex2f(x + w, y0);
	glVertex2f(x + w, y0 + h);
	glVertex2f(x, y0 + h);
	glEnd();
}

void fillCircle(float cx, float cyTop, float r)
{
	float cy = (float)winH - cyTop;
	glBegin(GL_TRIANGLE_FAN);
	glVertex2f(cx, cy);
	for (int i = 0; i <= 24; i++) {
		float a = 2.0f * PI * i / 24.0f;
		glVertex2f(cx + r * cosf(a), cy + r * sinf(a));
	}
	glEnd();
}

void ringCircle(float cx, float cyTop, float r)
{
	float cy = (float)winH - cyTop;
	glBegin(GL_LINE_LOOP);
	for (int i = 0; i < 24; i++) {
		float a = 2.0f * PI * i / 24.0f;
		glVertex2f(cx + r * cosf(a), cy + r * sinf(a));
	}
	glEnd();
}

int textWidth(void* font, const char* s)
{
	int w = 0;
	for (; *s; s++) {
		w += glutBitmapWidth(font, (unsigned char)*s);
	}
	return w;
}

void drawTextAt(void* font, float x, float baselineTop, const char* s)
{
	glRasterPos2f(x, (float)winH - baselineTop);
	for (; *s; s++) {
		glutBitmapCharacter(font, *s);
	}
}

void drawWrapped(void* font, float x, float firstBaseline, float maxW, float lineH, const char* s, int maxLines)
{
	char word[64];
	char line[160];
	char trial[240];
	line[0] = 0;
	int lines = 0;
	float y = firstBaseline;
	const char* p = s;

	while (*p && lines < maxLines) {
		while (*p == ' ') p++;
		int n = 0;
		while (*p && *p != ' ' && n < 63) {
			word[n++] = *p++;
		}
		word[n] = 0;
		if (n == 0) break;

		if (line[0]) {
			snprintf(trial, sizeof(trial), "%s %s", line, word);
		}
		else {
			snprintf(trial, sizeof(trial), "%s", word);
		}

		if (line[0] && textWidth(font, trial) > maxW) {
			drawTextAt(font, x, y, line);
			y += lineH;
			lines++;
			snprintf(line, sizeof(line), "%s", word);
		}
		else {
			snprintf(line, sizeof(line), "%s", trial);
		}
	}
	if (line[0] && lines < maxLines) {
		drawTextAt(font, x, y, line);
	}
}

void drawButtonBase(const Rect& r, bool on, bool hover)
{
	if (on) glColor3f(0.14f, 0.32f, 0.58f);
	else if (hover) glColor3f(0.24f, 0.26f, 0.35f);
	else glColor3f(0.15f, 0.16f, 0.22f);
	fillRect((float)r.x, (float)r.y, (float)r.w, (float)r.h);

	if (on) glColor3f(0.35f, 0.65f, 1.0f);
	else if (hover) glColor3f(0.65f, 0.70f, 0.85f);
	else glColor3f(0.30f, 0.32f, 0.42f);
	glLineWidth(2.0f);
	strokeRect((float)r.x, (float)r.y, (float)r.w, (float)r.h);
}

void drawPanel()
{
	void* big = GLUT_BITMAP_HELVETICA_18;
	void* med = GLUT_BITMAP_HELVETICA_12;
	void* tiny = GLUT_BITMAP_HELVETICA_10;
	char buf[64];

	glDisable(GL_TEXTURE_2D);
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	glColor3f(0.07f, 0.07f, 0.10f);
	fillRect(0.0f, 0.0f, (float)PANEL_W, (float)winH);
	glColor3f(0.22f, 0.24f, 0.32f);
	fillRect(0.0f, 0.0f, 2.0f, (float)winH);

	glColor3f(1.0f, 1.0f, 1.0f);
	drawTextAt(big, 14.0f, 32.0f, "InkFlow");
	glColor3f(0.60f, 0.66f, 0.78f);
	drawTextAt(tiny, 14.0f, 48.0f, "Multimodal Interactive Fluid Simulator");

	glColor3f(0.50f, 0.72f, 1.0f);
	drawTextAt(med, 14.0f, 78.0f, "COLOR MODE");

	for (int i = 0; i < 4; i++) {
		int id = B_RAINBOW + i;
		const Rect& r = btnRect[id];
		bool on = (colorMode == i);
		drawButtonBase(r, on, hoverBtn == id);

		if (on) {
			glColor3f(1.0f, 1.0f, 1.0f);
			fillCircle((float)r.x + 14.0f, (float)r.y + 13.0f, 5.0f);
		}
		else {
			glColor3f(0.70f, 0.72f, 0.82f);
			ringCircle((float)r.x + 14.0f, (float)r.y + 13.0f, 5.0f);
		}

		glColor3f(1.0f, 1.0f, 1.0f);
		drawTextAt(med, (float)r.x + 26.0f, (float)r.y + 17.0f, buttons[id].label);

		glBegin(GL_QUAD_STRIP);
		for (int k = 0; k <= 16; k++) {
			float t = (float)k / 16.0f;
			float cr, cg, cb;
			inkColorMode(i, t, cr, cg, cb);
			glColor3f(cr, cg, cb);
			float xx = (float)r.x + 6.0f + (float)(r.w - 12) * t;
			glVertex2f(xx, (float)winH - ((float)r.y + (float)r.h - 9.0f));
			glVertex2f(xx, (float)winH - ((float)r.y + (float)r.h - 4.0f));
		}
		glEnd();
	}

	glColor3f(0.50f, 0.72f, 1.0f);
	drawTextAt(med, 14.0f, 190.0f, "SETTINGS");

	for (int i = 0; i < 5; i++) {
		Slider& s = sliders[i];
		int top = SL_TOP + i * SL_STEP;
		bool act = (activeSlider == i);
		bool hov = (hoverSlider == i);

		glColor3f(1.0f, 1.0f, 1.0f);
		drawTextAt(med, (float)SL_X, (float)top + 14.0f, s.label);

		snprintf(buf, sizeof(buf), s.fmt, *s.val);
		glColor3f(0.75f, 0.85f, 1.0f);
		drawTextAt(med, (float)(SL_X + SL_W - textWidth(med, buf)), (float)top + 14.0f, buf);

		float t = clampf((*s.val - s.mn) / (s.mx - s.mn), 0.0f, 1.0f);

		glColor3f(0.25f, 0.26f, 0.33f);
		fillRect((float)SL_X, (float)top + 28.0f, (float)SL_W, 6.0f);
		glColor3f(0.25f, 0.60f, 1.0f);
		fillRect((float)SL_X, (float)top + 28.0f, (float)SL_W * t, 6.0f);

		float kx = (float)SL_X + (float)SL_W * t;
		if (act || hov) {
			glColor3f(0.35f, 0.65f, 1.0f);
			glLineWidth(2.0f);
			ringCircle(kx, (float)top + 31.0f, 11.0f);
		}
		glColor3f(1.0f, 1.0f, 1.0f);
		fillCircle(kx, (float)top + 31.0f, act ? 9.0f : 7.0f);
	}

	glColor3f(0.50f, 0.72f, 1.0f);
	drawTextAt(med, 14.0f, 448.0f, "CONTROLS");

	for (int id = B_DEMO; id <= B_HELP; id++) {
		const Rect& r = btnRect[id];
		bool on = buttons[id].toggle && buttonOn(id);
		drawButtonBase(r, on, hoverBtn == id);

		glColor3f(1.0f, 1.0f, 1.0f);
		drawTextAt(med, (float)r.x + 10.0f, (float)r.y + 19.0f, buttons[id].label);

		if (buttons[id].toggle) {
			const char* st = on ? "ON" : "OFF";
			if (on) glColor3f(0.55f, 1.0f, 0.65f);
			else glColor3f(0.65f, 0.67f, 0.75f);
			drawTextAt(med, (float)(r.x + r.w - 10 - textWidth(med, st)), (float)r.y + 19.0f, st);
		}
	}

	float tipTop = (float)(winH - 70);
	if (tipTop < 660.0f) tipTop = 660.0f;
	glColor3f(0.11f, 0.12f, 0.17f);
	fillRect(10.0f, tipTop, (float)(PANEL_W - 20), 58.0f);
	glColor3f(0.50f, 0.72f, 1.0f);
	drawTextAt(tiny, 18.0f, tipTop + 12.0f, "TIP");
	glColor3f(0.90f, 0.92f, 0.97f);
	drawWrapped(med, 18.0f, tipTop + 26.0f, 262.0f, 14.0f, currentTip(), 3);

	glDisable(GL_BLEND);
}

void drawText(float x, float y, const char* s)
{
	glRasterPos2f(x, y);
	for (; *s; s++) {
		glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, *s);
	}
}

void drawHud()
{
	char line[160];

	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	glColor4f(0.0f, 0.0f, 0.0f, 0.5f);
	glBegin(GL_QUADS);
	glVertex2f(0.0f, 0.87f);
	glVertex2f(0.62f, 0.87f);
	glVertex2f(0.62f, 1.0f);
	glVertex2f(0.0f, 1.0f);
	glVertex2f(0.0f, 0.0f);
	glVertex2f(0.62f, 0.0f);
	glVertex2f(0.62f, 0.13f);
	glVertex2f(0.0f, 0.13f);
	glEnd();
	glDisable(GL_BLEND);

	glColor3f(1.0f, 1.0f, 1.0f);

	snprintf(line, sizeof(line), "Ink Fluid  |  %d FPS  |  brush %d  |  force %.3f  |  %s", fps, getBrush(), force, buttons[B_RAINBOW + colorMode].label);
	drawText(0.012f, 0.972f, line);

	if (camEnabled) {
		snprintf(line, sizeof(line), "Input: camera + mouse  (gain %.3f)", camGain);
	}
	else {
		snprintf(line, sizeof(line), "Input: mouse only");
	}
	drawText(0.012f, 0.942f, line);

	int st = camState;
	if (st == 0) {
		snprintf(line, sizeof(line), "Camera: starting...");
	}
	else if (st == 1) {
		float br = camBrightness;
		if (br < 25.0f) {
			snprintf(line, sizeof(line), "Camera %d OK  |  brightness %.0f  TOO DARK: add light", (int)camIndex, br);
		}
		else {
			snprintf(line, sizeof(line), "Camera %d OK  |  brightness %.0f", (int)camIndex, br);
		}
	}
	else {
		snprintf(line, sizeof(line), "Camera: not found - mouse mode only");
	}
	drawText(0.012f, 0.912f, line);

	const char* faceTxt = "OFF";
	if (faceState == 2) {
		faceTxt = "N/A (xml not found)";
	}
	else if (faceFilter) {
		faceTxt = "ON";
	}
	const char* skinTxt = skinFilter ? "ON" : "OFF";
	snprintf(line, sizeof(line), "Filter: speed>%.1f | face %s | skin %s", camThresh, faceTxt, skinTxt);
	drawText(0.012f, 0.882f, line);

	if (logFile) {
		glColor3f(1.0f, 0.35f, 0.35f);
		drawText(0.012f, 0.820f, "REC: logging frame times to CSV (press l to stop)");
		glColor3f(1.0f, 1.0f, 1.0f);
	}

	if (debugInfo) {
		snprintf(line, sizeof(line), "DEBUG mouse %d,%d  window %dx%d  panel from x=%d", dbgX, dbgY, winW, winH, winW - PANEL_W);
		drawText(0.012f, 0.850f, line);
	}

	drawText(0.012f, 0.102f, "f: face filter   k: skin filter   v / b: motion threshold");
	drawText(0.012f, 0.072f, "Left-drag: stir ink    c: clear    d: demo    Esc: exit");
	drawText(0.012f, 0.042f, "m: camera on/off   n: next camera   p: preview   h: hide HUD");
	drawText(0.012f, 0.012f, "[ ] force   , . camera gain   + - brush   1-4 color mode   g: guide");
}

void drawPreview()
{
	if (!showPreview || camState != 1) return;

	{
		std::lock_guard<std::mutex> lock(camMutex);
		glBindTexture(GL_TEXTURE_2D, texCam);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, PW, PW, 0, GL_RGB, GL_UNSIGNED_BYTE, previewPix);
	}

	glColor3f(1.0f, 1.0f, 1.0f);
	glBegin(GL_QUADS);
	glTexCoord2f(0.0f, 1.0f); glVertex2f(0.74f, 0.02f);
	glTexCoord2f(1.0f, 1.0f); glVertex2f(0.98f, 0.02f);
	glTexCoord2f(1.0f, 0.0f); glVertex2f(0.98f, 0.20f);
	glTexCoord2f(0.0f, 0.0f); glVertex2f(0.74f, 0.20f);
	glEnd();

	glDisable(GL_TEXTURE_2D);
	glColor3f(1.0f, 1.0f, 1.0f);
	glLineWidth(2.0f);
	glBegin(GL_LINE_LOOP);
	glVertex2f(0.74f, 0.02f);
	glVertex2f(0.98f, 0.02f);
	glVertex2f(0.98f, 0.20f);
	glVertex2f(0.74f, 0.20f);
	glEnd();
}

void drawGuide(int sw)
{
	void* big = GLUT_BITMAP_HELVETICA_18;
	void* med = GLUT_BITMAP_HELVETICA_12;

	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluOrtho2D(0.0, (double)sw, 0.0, (double)winH);

	glDisable(GL_TEXTURE_2D);
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	float bw = 580.0f;
	float bh = 270.0f;
	float bx = ((float)sw - bw) * 0.5f;
	float by = ((float)winH - bh) * 0.5f;

	glColor4f(0.0f, 0.0f, 0.0f, 0.80f);
	glBegin(GL_QUADS);
	glVertex2f(bx, by);
	glVertex2f(bx + bw, by);
	glVertex2f(bx + bw, by + bh);
	glVertex2f(bx, by + bh);
	glEnd();

	glColor3f(0.35f, 0.65f, 1.0f);
	glLineWidth(2.0f);
	glBegin(GL_LINE_LOOP);
	glVertex2f(bx, by);
	glVertex2f(bx + bw, by);
	glVertex2f(bx + bw, by + bh);
	glVertex2f(bx, by + bh);
	glEnd();

	const char* lines[7] = {
		"Welcome to InkFlow",
		"Drag the mouse over the canvas to stir the ink,",
		"or wave your hand in front of the camera.",
		"Use the panel on the right for colors, sliders and filters.",
		"Tip: keep your hands below your face and use good light.",
		"Keys:  c clear    d demo    m camera    h HUD    g guide",
		"Click or press any key to start"
	};

	for (int i = 0; i < 7; i++) {
		void* font = (i == 0) ? big : med;
		float y = by + bh - 42.0f - (float)i * 30.0f;
		if (i == 0) glColor3f(1.0f, 1.0f, 1.0f);
		else if (i == 6) glColor3f(0.55f, 1.0f, 0.65f);
		else glColor3f(0.88f, 0.90f, 0.96f);
		float x = bx + (bw - (float)textWidth(font, lines[i])) * 0.5f;
		glRasterPos2f(x, y);
		for (const char* c = lines[i]; *c; c++) {
			glutBitmapCharacter(font, *c);
		}
	}

	glDisable(GL_BLEND);
}

void myInit()
{
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

	glGenTextures(1, &tex);
	glBindTexture(GL_TEXTURE_2D, tex);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);

	glGenTextures(1, &texCam);
	glBindTexture(GL_TEXTURE_2D, texCam);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);

	clearAll();
	initLayout();
}

void display()
{
	double frameT0 = nowMs();
	syncSize();
	glClear(GL_COLOR_BUFFER_BIT);
	int sw = winW - PANEL_W;

	glViewport(0, 0, sw, winH);
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluOrtho2D(0.0, 1.0, 0.0, 1.0);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	glDisable(GL_BLEND);
	glEnable(GL_TEXTURE_2D);

	for (int j = 0; j < N; j++) {
		for (int i = 0; i < N; i++) {
			int k = IX(i + 1, j + 1);
			float r = 1.0f - expf(-dR[k] * 1.5f);
			float g = 1.0f - expf(-dG[k] * 1.5f);
			float b = 1.0f - expf(-dB[k] * 1.5f);
			int p = (i + j * N) * 3;
			pixels[p + 0] = (unsigned char)(r * 255.0f);
			pixels[p + 1] = (unsigned char)(g * 255.0f);
			pixels[p + 2] = (unsigned char)(b * 255.0f);
		}
	}

	glBindTexture(GL_TEXTURE_2D, tex);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, N, N, 0, GL_RGB, GL_UNSIGNED_BYTE, pixels);

	glColor3f(1.0f, 1.0f, 1.0f);
	glBegin(GL_QUADS);
	glTexCoord2f(0.0f, 0.0f); glVertex2f(0.0f, 0.0f);
	glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 0.0f);
	glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 1.0f);
	glTexCoord2f(0.0f, 1.0f); glVertex2f(0.0f, 1.0f);
	glEnd();

	drawPreview();

	glDisable(GL_TEXTURE_2D);
	if (showHud) drawHud();
	if (showGuide) drawGuide(sw);

	glViewport(sw, 0, PANEL_W, winH);
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluOrtho2D(0.0, (double)PANEL_W, 0.0, (double)winH);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	drawPanel();

	glutSwapBuffers();

	double frameT1 = nowMs();
	if (logFile && lastFrameT0 > 0.0) {
		fprintf(logFile, "%.3f,%.3f,%.3f,%.3f,%s\n", (frameT0 - logStartMs) / 1000.0, frameT0 - lastFrameT0, simMs, frameT1 - frameT0, scenarioName());
	}
	lastFrameT0 = frameT0;
}

void reshape(int w, int h)
{
	if (w < 1) w = 1;
	if (h < 1) h = 1;
	winW = w;
	winH = h;
	glViewport(0, 0, w, h);
}

void update(int value)
{
	double simT0 = nowMs();
	frames++;
	int now = glutGet(GLUT_ELAPSED_TIME);
	if (now - fpsStamp >= 1000) {
		fps = frames;
		frames = 0;
		fpsStamp = now;
	}

	if (demo) {
		demoT += 0.03f;
		float cx1 = N * (0.5f + 0.32f * sinf(demoT * 1.3f));
		float cy1 = N * (0.5f + 0.32f * cosf(demoT * 1.7f));
		float vx1 = cosf(demoT * 1.3f) * 0.12f;
		float vy1 = -sinf(demoT * 1.7f) * 0.15f;

		float r, g, b;
		getInkColor(hue, r, g, b);
		addSplat(cx1, cy1, vx1, vy1, r, g, b);

		getInkColor(hue + 0.5f, r, g, b);
		addSplat(N - cx1, N - cy1, -vx1, -vy1, r, g, b);

		hue += 0.003f;
	}

	applyCameraFlow();

	velStep();
	advectDens(dR);
	advectDens(dG);
	advectDens(dB);

	float fadeMul = 1.0f - fadeVal;
	for (int i = 0; i < SZ; i++) {
		u[i] *= 0.999f;
		v[i] *= 0.999f;
		dR[i] *= fadeMul;
		dG[i] *= fadeMul;
		dB[i] *= fadeMul;
	}

	simMs = nowMs() - simT0;

	glutPostRedisplay();
	glutTimerFunc(16, update, 0);
}

void mouseHandler(int button, int state, int x, int y)
{
	syncSize();
	dbgX = x;
	dbgY = y;
	int sw = winW - PANEL_W;

	if (state == GLUT_UP) {
		if (button == GLUT_LEFT_BUTTON) {
			dragging = false;
			activeSlider = -1;
		}
		return;
	}

	if (showGuide) {
		showGuide = false;
		return;
	}

	if (x >= sw) {
		if (button == GLUT_LEFT_BUTTON) {
			int px = x - sw;
			int b = hitButton(px, y);
			if (b >= 0) {
				pressButton(b);
				return;
			}
			int s = hitSlider(px, y);
			if (s >= 0) {
				activeSlider = s;
				setSliderFromMouse(s, x);
			}
		}
		return;
	}

	if (button == GLUT_LEFT_BUTTON) {
		dragging = true;
		lastX = x;
		lastY = y;
		float r, g, b;
		getInkColor(hue, r, g, b);
		addSplat(x * (float)N / sw + 0.5f, (winH - y) * (float)N / winH + 0.5f, 0.0f, 0.0f, r, g, b);
	}
	if (button == GLUT_RIGHT_BUTTON) {
		clearAll();
	}
}

void motionHandler(int x, int y)
{
	syncSize();
	dbgX = x;
	dbgY = y;
	if (activeSlider >= 0) {
		setSliderFromMouse(activeSlider, x);
		return;
	}
	if (!dragging) return;

	int sw = winW - PANEL_W;

	float dxp = clampf((float)(x - lastX) * REF / (float)sw, -40.0f, 40.0f);
	float dyp = clampf((float)(lastY - y) * REF / (float)winH, -40.0f, 40.0f);

	float gx0 = lastX * (float)N / sw + 0.5f;
	float gy0 = (winH - lastY) * (float)N / winH + 0.5f;
	float gx1 = x * (float)N / sw + 0.5f;
	float gy1 = (winH - y) * (float)N / winH + 0.5f;

	float len = sqrtf((gx1 - gx0) * (gx1 - gx0) + (gy1 - gy0) * (gy1 - gy0));
	float spacing = fmaxf(1.0f, getBrush() * 0.6f);
	int samples = (int)(len / spacing) + 1;

	for (int s = 1; s <= samples; s++) {
		float t = (float)s / samples;
		float r, g, b;
		getInkColor(hue, r, g, b);
		addSplat(gx0 + (gx1 - gx0) * t, gy0 + (gy1 - gy0) * t, dxp * force, dyp * force, r, g, b);
	}

	hue += 0.004f;
	lastX = x;
	lastY = y;
}

void passiveHandler(int x, int y)
{
	syncSize();
	dbgX = x;
	dbgY = y;
	int sw = winW - PANEL_W;
	int nb = -1;
	int ns = -1;

	if (x >= sw) {
		int px = x - sw;
		nb = hitButton(px, y);
		if (nb < 0) ns = hitSlider(px, y);
	}
	hoverBtn = nb;
	hoverSlider = ns;

	int cursor = (nb >= 0 || ns >= 0) ? GLUT_CURSOR_INFO : GLUT_CURSOR_LEFT_ARROW;
	if (cursor != curCursor) {
		glutSetCursor(cursor);
		curCursor = cursor;
	}
}

void keyHandler(unsigned char key, int x, int y)
{
	if (key == 27) quitApp();
	if (showGuide) {
		showGuide = false;
		return;
	}
	if (key == 'c') clearAll();
	if (key == 'd') demo = !demo;
	if (key == 'm') camEnabled = !camEnabled;
	if (key == 'n') camSwitch = true;
	if (key == 'p') showPreview = !showPreview;
	if (key == 'h') showHud = !showHud;
	if (key == 'g') showGuide = true;
	if (key == 'i') debugInfo = !debugInfo;
	if (key == 'l') {
		if (logFile) stopLog();
		else startLog();
	}
	if (key == 'f') faceFilter = !faceFilter;
	if (key == 'k') skinFilter = !skinFilter;
	if (key == '1') colorMode = 0;
	if (key == '2') colorMode = 1;
	if (key == '3') colorMode = 2;
	if (key == '4') colorMode = 3;
	if (key == 'v') camThresh = fmaxf(0.3f, camThresh - 0.2f);
	if (key == 'b') camThresh = fminf(6.0f, camThresh + 0.2f);
	if (key == '+' || key == '=') brushF = fminf(20.0f, brushF + 1.0f);
	if (key == '-') brushF = fmaxf(1.0f, brushF - 1.0f);
	if (key == '[') force = fmaxf(0.003f, force * 0.8f);
	if (key == ']') force = fminf(0.05f, force * 1.25f);
	if (key == ',') camGain = fmaxf(0.01f, camGain * 0.8f);
	if (key == '.') camGain = fminf(0.2f, camGain * 1.25f);
}

int main(int argc, char** argv)
{
	cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);

	glutInit(&argc, argv);
	glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
	glutInitWindowSize(INIT_W, INIT_H);
	glutInitWindowPosition(60, 20);
	glutCreateWindow("InkFlow: A Multimodal (Mouse + Webcam) Interactive Fluid Simulator");
	myInit();

	camThread = std::thread(cameraThread);
	atexit(shutdownCamera);
	atexit(stopLog);

	glutDisplayFunc(display);
	glutReshapeFunc(reshape);
	glutMouseFunc(mouseHandler);
	glutMotionFunc(motionHandler);
	glutPassiveMotionFunc(passiveHandler);
	glutKeyboardFunc(keyHandler);
	glutTimerFunc(16, update, 0);
	glutMainLoop();

	shutdownCamera();
	return 0;
}