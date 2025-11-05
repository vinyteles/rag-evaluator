from pydantic import BaseModel
import yaml

class EvaluationSettings(BaseModel):
    input_path: str
    output_path: str
    threads_num: int

class Settings(BaseModel):
    evaluation: EvaluationSettings


def load_settings() -> Settings:
    with open('config/settings.yaml', 'r') as f:
        data = yaml.safe_load(f)
    
    settings = Settings(
        evaluation=EvaluationSettings(**data["evaluation"])
    )

    return settings
