# ANPR Demo Project

This repo now includes a local demo app for your FA-2 number plate recognition project. It uses your trained `anpr_best.pt` model for plate detection and a FastAPI + React interface for live demonstration on your machine.

## What is included

- `anpr_best.pt`: trained YOLOv8 plate detector
- `backend/`: FastAPI inference API
- `frontend/`: React + Vite presentation UI
- `inference_results.jpg`, `training_curves.jpg`, `ocr_ds3_results.jpg`: outputs from your experiments
- `REPORT_ANSWERS.md`: clean points for the handwritten report
- `SUBMISSION_CHECKLIST.md`: what to submit and what to verify

## Local demo setup

### 1. Backend

Open a terminal in the project root and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
pip install torch
uvicorn backend.app:app --reload
```

The API will start at `http://127.0.0.1:8000`.

### 2. Frontend

Open a second terminal in the project root and run:

```powershell
cd frontend
npm install
npm run dev
```

The UI will start at `http://127.0.0.1:5173`.

### Quick start

After dependencies are installed once, you can launch both windows with:

```powershell
.\start-demo.ps1
```

## Demo flow

1. Start backend and frontend.
2. Open the React app in the browser.
3. Upload a vehicle image from your laptop.
4. Show the detected bounding box, crop, plate text, and saved project result images.

## Suggested GitHub repo structure

Keep these items in the repo before submission:

- training / preprocessing notebook or Python code
- local inference app
- trained model path or release link if file size is too large
- screenshots of input/output
- report support docs
- README with setup instructions

## Notes

- The backend serves root-level `.jpg` outputs under `/assets`, so your existing result images automatically appear in the UI.
- `numpy<2` is pinned because EasyOCR is more stable with that version range on Windows.
- OpenCV is constrained below `4.11` so it remains compatible with that NumPy version.
- If `torch` is already installed on your machine, you can skip reinstalling it.
- If you want GPU inference locally, install the CUDA-enabled PyTorch build that matches your system.
- EasyOCR downloads its own OCR weights on the first run, so keep internet on for that first launch.
