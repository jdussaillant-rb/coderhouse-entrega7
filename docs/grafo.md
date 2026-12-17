# Grafo del orquestador

Sale tal cual de `construir_grafo(...).get_graph().draw_mermaid()`; `tests/test_grafo.py` verifica que coincida con el grafo. Las flechas punteadas son aristas condicionales.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintetizador(sintetizador)
	validacion(validacion)
	detectar_accion(detectar_accion)
	aprobacion_humana(aprobacion_humana)
	ejecutar_accion(ejecutar_accion)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analista --> supervisor;
	aprobacion_humana --> ejecutar_accion;
	detectar_accion -.-> __end__;
	detectar_accion -.-> aprobacion_humana;
	investigador --> supervisor;
	sintetizador --> validacion;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> sintetizador;
	validacion -. &nbsp;__end__&nbsp; .-> detectar_accion;
	validacion -.-> sintetizador;
	ejecutar_accion --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
