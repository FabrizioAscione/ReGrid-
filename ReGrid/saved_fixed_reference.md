# Riferimento archiviato e nuova run barrel

Per riprodurre questo caso studio, usa `genetic_fixed_reference_source="outputs_barrel"`
per caricare la fixed base del caso barrel: 220 aste senza diagonali, massa 18.674770 t.
Geometria, sezioni, indicatori strutturali e denominatori degli obiettivi
provengono dai risultati salvati; non viene eseguita una nuova ottimizzazione
o analisi del riferimento. L'archivio non viene modificato.

Il caricamento controlla coordinate, connettivita', assegnazioni delle sezioni
e peso ricostruito. Un archivio mancante o incompatibile interrompe la run
senza sostituirlo automaticamente con un riferimento ricalcolato.

I candidati usano `grid=2`, movimenti dei nodi e on/off delle diagonali
specchiati sui quarti. Tutte le aste presenti sono considerate dal matching;
il gate del riuso e' disattivato. Le altre impostazioni restano quelle attuali.

La popolazione `None` viene risolta come 10 volte il numero delle variabili
attive: 32 geometriche + 25 diagonali = 57, quindi 570 individui. La run
multiobiettivo usa 2 generazioni con campionamento iniziale LHS.

Gli archivi dei casi studio sono dati esterni. Per scegliere un archivio usare `--fixed-reference-dir PERCORSO` oppure
l'override `genetic_fixed_reference_source`. Impostarlo a `None` ripristina
il calcolo di un nuovo riferimento. Per altre geometrie serve un archivio
compatibile con quel caso studio.

Avviare una nuova ottimizzazione quando cambia il riferimento: le valutazioni
di una vecchia run possono avere denominatori diversi. I nuovi risultati
salvano il percorso e l'hash del riepilogo sorgente; Saved Pareto mantiene
quel riferimento anche riaprendo la run.

Verifica rapida: `.venv\Scripts\python.exe -m unittest test_saved_fixed_reference test_genetic_generations`.
