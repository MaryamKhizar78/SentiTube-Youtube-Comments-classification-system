# SentiTube

Sentiment analysis of YouTube comments.

```
Streamlit (frontend)  --HTTP-->  FastAPI (backend)  -->  BiLSTM model + CSV dataset + YouTube API
```

## Folder structure

```
senti-tube/
├── backend/
│   ├── main.py            FastAPI server
│   └── train.py           trains the model, writes metrics
├── frontend/
│   ├── app.py             Streamlit interface
│   └── .streamlit/config.toml
├── data/                  put mrbeast_final_dataset.csv here
├── model/                 mrbeast_sentiment_model.keras goes here
├── .env.example           copy to .env and add your API key
└── requirements.txt
```

## Setup

1. **Install** (Python 3.10 to 3.12 recommended):
   ```
   pip install -r requirements.txt
   ```
2. **Add your files** from Colab:
   - `mrbeast_final_dataset.csv` into `data/`
   - `mrbeast_sentiment_model.keras` into `model/`
   - If you don't have the model file, run `python backend/train.py` once. It trains the model from the CSV and also writes `model/metrics.json` for the Model tab.
3. **API key** (needed only for the "Analyze a video" tab): copy `.env.example` to `.env` and paste your YouTube key after `YOUTUBE_API_KEY=`.

## Run

Windows: double-click `run_windows.bat`.
Mac/Linux: `./run_mac_linux.sh`.

Or manually, in two terminals:

```
cd backend
uvicorn main:app --port 8000
```
```
cd frontend
streamlit run app.py
```

- App: http://localhost:8501
- API docs (test every endpoint): http://localhost:8000/docs

## API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Server status and dataset size |
| `POST /predict` | Sentiment of one comment |
| `GET /data/stats` | Dataset counts, per-video breakdown |
| `GET /data/sample` | Random comments, optionally by label |
| `GET /model/metrics` | Test accuracy, per-class report, confusion matrix |
| `POST /youtube/analyze` | Fetch a video's comments and classify them |

## Notes

- The training labels come from VADER, a rule-based tool, not from human annotators. Say this in your report.
- The model handles English only.
- Never commit your `.env` file or share your API key.
