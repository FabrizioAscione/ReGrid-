# Scala della deformata

I fattori fissi 20 e 200 delle figure in `unitled.py` sono sostituiti da:

```python
deformed_scale = _batch_overrides.get("deformed_scale", None)
deformed_auto_ratio = float(_batch_overrides.get("deformed_auto_ratio", 0.03))
deformed_max_auto_scale = float(_batch_overrides.get("deformed_max_auto_scale", 10.0))
deformed_export_html = bool(_batch_overrides.get("deformed_export_html", True))
```

- `deformed_scale=None`: scala automatica. Il massimo spostamento traslazionale
  visualizzato è al massimo il 3% della dimensione maggiore del modello.
  Il fattore automatico non supera 10; può scendere sotto 1 per deformazioni
  reali molto grandi. Con spostamenti nulli si usa 1.
- `deformed_scale=1`: scala reale.
- `deformed_scale=5`, per esempio: amplificazione manuale di cinque volte.
- `deformed_auto_ratio`: frazione della dimensione del modello usata come
  obiettivo quando la scala è automatica.
- `deformed_export_html=False`: disabilita la generazione dei visualizzatori.

Le immagini indicano il fattore effettivo e il massimo spostamento reale.
I limiti della vista includono sia la geometria originale sia quella deformata,
anche quando viene scelta una scala manuale elevata.

Accanto a `deformed_shape.png` viene salvato `deformed_shape.html`, che si apre
nel browser senza connessione o dipendenze esterne. La deformata elastica usa
`elastic_deformed_shape.html`; la figura trazione/compressione usa
`tension_compression_shape.html`. I file vengono generati anche per le singole
soluzioni Pareto analizzate, nelle rispettive cartelle di output.

Il visualizzatore offre cursore e campo numerico per la scala, pulsanti
Automatica / Scala reale 1x / Indeformata 0x, rotazione con trascinamento, zoom
con la rotella e riferimento indeformato attivabile. Conserva i colori degli
elementi della figura corrispondente e mostra il massimo spostamento reale e
quello visualizzato. I controlli usano una copia salvata dello stato e non
richiedono di rieseguire l'analisi o tenere OpenSees aperto. La scala è solo
grafica e non modifica risultati o verifiche.

Esempio riproducibile, basato su una piccola analisi elastica di una volta:

```powershell
.\.venv\Scripts\python.exe generate_deformation_example.py
.\.venv\Scripts\python.exe -m unittest test_deformation_viewer -v
```

Output: `outputs_ai/deformation_viewer_example/deformed_shape.html`.
