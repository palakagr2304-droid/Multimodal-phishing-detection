from fastapi import FastAPI

app = FastAPI(title="Phishing Detection Engine API")


@app.get("/health")
def health_check():
    return {"status": "ok"}
