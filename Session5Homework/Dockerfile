FROM agrigorev/zoomcamp-model:2025

RUN pip install fastapi uvicorn pydantic scikit-learn

WORKDIR /app

COPY main.py .


EXPOSE 9696

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9696"]