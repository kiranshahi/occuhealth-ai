# occuhealth-ai
An explainable, agentic AI decision-support platform for occupational health surveillance.

### Datasets:
The project uses publicly available datasets from the National Health Interview Survey (NHIS), conducted by the National Center for Health Statistics (NCHS), CDC, United States.

| Dataset | Description|
| ------------- | ------------- |
|[Adult Health 2025](https://www.cdc.gov/nchs/nhis/documentation/2025-nhis.html)|Contains 24,215 adult respondents and 577 variables covering demographics, employment, lifestyle, chronic health conditions, mental health, musculoskeletal pain and sickness absence.|
|[Adult Health 2015](https://archive.cdc.gov/www_cdc_gov/nchs/nhis/nhis_2015_data_release.htm)|Contains 33,672 adult respondents and 650 variables, including the Occupational Health Supplement (OHS). Provides detailed information on occupation, industry, workplace exposures, physical exertion, working conditions, psychosocial factors and work-related health conditions.|


### How to run
Please run the following command in your terminal. Also make sure that you have installed `fastapi uvicorn`


`python -m uvicorn api.main:app --reload`

### Retrieval Augmented Generation (RAG)

Vector database: chromadb
embedding: all-MiniLM-L6-v2

##### For retrieval test
`curl -X 'POST' 'http://127.0.0.1:8000/rag/search' -H 'accept: */*' \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "How can employers manage workplace stress?",
    "k": 3
}'`