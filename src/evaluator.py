import pandas as pd
from config.settings import Settings, load_settings
from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics._factual_correctness import FactualCorrectness
import requests
import queue
import threading
from tqdm import tqdm
import requests
import os
from google import genai




class Evaluator:

    def __init__(self, settings: Settings):
        self.client = genai.Client(api_key="SUA_API_KEY")
        self.settings = settings

    def evaluate(self):
        def generate_response(samples_queue: queue.Queue, progress, dataset, lock) -> str:
            while True:
                try:
                    row = samples_queue.get()
                    
                    if row is None:
                        return
                    
                    # CHAMADA A APLICAÇÃO PARA FORNECER A RESPOSTA
                    response = self.call_rag_model(user_input=row["user_input"])

                    with lock:
                        sample = SingleTurnSample(
                            user_input=row["user_input"],
                            reference=row["reference"],
                            response=str(response)
                        )
                        dataset.append(sample)
                        progress.update(1)
                
                except Exception as e:
                    print(e)
                
                finally:
                    samples_queue.task_done()

        df = pd.read_csv(self.settings.evaluation.input_path)

        samples_queue = queue.Queue()
        threads = []

        dataset = []

        lock = threading.Lock()

        for _, row in df.iterrows():
            samples_queue.put(row)

        for _ in range(self.settings.evaluation.threads_num):
            samples_queue.put(None)

        progress = tqdm(total=int(df.shape[0]), desc="Avaliando Modelo", ncols=100)

        for _ in range(self.settings.evaluation.threads_num):
            t = threading.Thread(target=generate_response, args=(samples_queue, progress, dataset, lock))
            threads.append(t)
            t.start()

        samples_queue.join()

        for t in threads:
            t.join()

        progress.close()

        df_dataset = pd.DataFrame([row.model_dump() for row in dataset])
        
        df_dataset.to_csv(self.settings.evaluation.output_path, index=False)

        result = evaluate(
            dataset=dataset,
            metrics=[FactualCorrectness],
            llm=self.gemini_llm,
        )

        # Salva os resultados em CSV
        df_scores = result.scores
        df_scores.to_csv("factual_correctness_scores.csv", index=False)

        return None


    def call_rag_model(self, user_input: str) -> str:
        

        url = os.environ["MODEL_API_URL"]
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["MODEL_TOKEN_API"]
        }

        data = {
            "question": user_input,
            "search_strategy": "hybrid",
            "chunk_strategy": "adaptive",
            "top_k": 10,
            "year": 2024,
            "use_self_rag": True,
            "max_iterations": 3,
            "confidence_threshold": 0.8,
            "use_cache": True,
            "timeout_seconds": 60
        }

        response = requests.post(url, headers=headers, json=data)

        print("Status code:", response.status_code)
        print("Resposta:")
        print(response.text)

    
    def gemini_llm(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model="gemini-2.5-pro",  # ou gemini-2.5-flash
            contents=prompt
        )
        return response.text


if __name__ == "__main__":
    settings = load_settings()
    evaluator = Evaluator(settings=settings)
    evaluator.evaluate()