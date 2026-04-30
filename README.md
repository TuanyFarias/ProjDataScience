# Pesquisa: Análise do trade-off entre desempenho e consumo computacional de modelos de Machine Learning sob restrições de recursos: uma simulação de cenários Edge e Cloud
## O código visa aplicar o cenário Edge e a simulação de ambientes Cloud analisando métricas e parâmetros estatísticos que sustentem a decisão de modelos, ambientes e datacenters. Visando a eficiência e o objetivo do produto em si. 

Para rodar: 

Ative a mmáquina virtual 

```
python -m venv venv
.venv/Script/Activate (ambiente Windows)
```

Instale os pacotes necessários 

```
pip install tranformers datasets codecarbon psutil torch prometheus_client pandas scikit-learn numpy
```
Certifique-se de que tem o Docker instalado em sua máquina (será necessário para rodar a imagem do grafana e ver as métricas locais) 
Após isso, execute: 

```
docker compose up -d
```


