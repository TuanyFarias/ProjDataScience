from prometheus_client import start_http_server, Gauge 

g_latencia = Gauge('ml_latencia_ms', 'Latência (ms)', ['cenario', 'modelo'])
g_ram = Gauge('ml_ram_mb', 'RAM usada (MB)', ['cenario', 'modelo'])
g_acuracia = Gauge('ml_acuracia', 'Acurácia acumulada', ['cenario', 'modelo'])
g_kwh = Gauge('ml_kwh_acm', 'kWh acumulado', ['cenario', 'modelo'])


start_http_server(8000)

