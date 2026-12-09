# occuhealth-ai
An explainable, agentic AI decision-support prototype for occupational health surveillance.

OccuHealth-AI integrates machine learning (ML), explainable AI (XAI), retrieval-augmented generation (RAG), and large language model (LLM) tool orchestration to explore sickness absence, analyse structured health data, and return evidence-informed occupational health guidance.

![Sytem Preview](docs/img/demo.png)

## System architecture
![OccuHealth-AI Architecture](docs/img/system-architecture.png)

### Datasets:
The project uses publicly available datasets from the National Health Interview Survey (NHIS), conducted by the National Center for Health Statistics (NCHS), CDC, United States.

| Dataset | Description|
| ----------------- | ------------- |
|[Adult Health 2025](https://www.cdc.gov/nchs/nhis/documentation/2025-nhis.html)|Contains 24,215 adult respondents and 577 variables covering demographics, employment, lifestyle, chronic health conditions, mental health, musculoskeletal pain and sickness absence.|
|[Adult Health 2015](https://archive.cdc.gov/www_cdc_gov/nchs/nhis/nhis_2015_data_release.htm)|Contains 33,672 adult respondents and 650 variables, including the Occupational Health Supplement (OHS). Provides detailed information on occupation, industry, workplace exposures, physical exertion, working conditions, psychosocial factors and work-related health conditions.|


### How to run
Please run the following command in your terminal. Also make sure that you have installed `fastapi uvicorn`


```
python -m uvicorn api.main:app --reload
```

##### Frontend dependencies
- [Angular CLI       : 21.2.11](https://angular.dev/installation)
- [Node.js           : 24.18.0](https://nodejs.org/en/download)
- Package Manager   : npm 11.16.0


To run UI, please go inside frontend folder and run following command
```
ng serve
```


### Retrieval Augmented Generation (RAG)

Vector database: chromadb
embedding: all-MiniLM-L6-v2

##### For retrieval test

```
curl -X 'POST' 'http://127.0.0.1:8000/rag/search' -H 'accept: */*' \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "How can employers manage workplace stress?",
    "k": 3
}'
```


### Agentic AI
API call to end point `/agent/ask` will activate AI Agnet. Which will use Qwen3 to decide which tool is needed for given question.
Currently available tools are
- ML classifier 
- SHAP explainer
- RAG pipline

#### AGENT test case

##### RAG
```json
{
  "question": "How can employers manage workplace stress?"
}
```

##### Machine learning prediction
```json
{
  "question": "Show the historical absence classifier output for the fictional demo profile.",
  "demo_profile": "demo_a"
}
```

#### Multi tool orchestration
```json
{
  "question": "Explain the fictional demo prediction and provide general guidance on workplace stress.",
  "demo_profile": "demo_b"
}
```
