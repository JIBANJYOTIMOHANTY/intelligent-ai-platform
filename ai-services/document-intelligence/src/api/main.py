from fastapi import FastAPI

app = FastAPI(
    title="Document Intelligence API",
    description="AI-powered document classification service",
    version="1.0.0"
)

@app.get("/")
def root():
    return {
        "message": "Document Intelligence API is running",
        "status": "healthy"
    }