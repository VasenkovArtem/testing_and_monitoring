from pydantic import BaseModel, Field, ConfigDict

class PredictRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    age: int = Field(default=35)
    workclass: str = Field(default="Private")
    fnlwgt: int = Field(default=100000)
    education: str = Field(default="Bachelors")
    education_num: int = Field(default=13, alias="education.num")
    marital_status: str = Field(default="Married-civ-spouse", alias="marital.status")
    occupation: str = Field(default="Exec-managerial")
    relationship: str = Field(default="Husband")
    race: str = Field(default="White")
    sex: str = Field(default="Male")
    capital_gain: int = Field(default=0, alias="capital.gain")
    capital_loss: int = Field(default=0, alias="capital.loss")
    hours_per_week: int = Field(default=40, alias="hours.per.week")
    native_country: str = Field(default="United-States", alias="native.country")

class PredictResponse(BaseModel):
    prediction: int
    probability: float

class UpdateModelRequest(BaseModel):
    run_id: str = Field(default="3181e3f736a54fc5829d9f3e093b7688")

class UpdateModelResponse(BaseModel):
    run_id: str