import pickle
from fastapi import FastAPI
from pydantic import BaseModel



def main():
    pass



    
model_file = '/code/pipeline_v2.bin'

with open(model_file, 'rb') as f_in:
    pipeline = pickle.load(f_in)

app = FastAPI()

class Customer(BaseModel):
    lead_source: str
    number_of_courses_viewed: int
    annual_income: float


@app.post('/predict')
def predict(customer: Customer):
    customer_dict = customer.model_dump()
    y_pred = pipeline.predict_proba([customer_dict])[0, 1]

    return {'score': float(y_pred)}


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)
