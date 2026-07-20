FROM agrigorev/model-2025-hairstyle:v1

RUN pip install --no-cache-dir \
    onnxruntime \
    pillow \
    numpy

COPY predict.py ${LAMBDA_TASK_ROOT}/predict.py

CMD ["predict.lambda_handler"]