# Mesh triangolate e controllo GA delle diagonali

Per una mesh quadrangolare (`grid=1`) è disponibile anche
`genetic_diagonal_topology_enabled`. Questa modalità aggiunge diagonali
candidate specchiate nei quattro quadranti e accetta uno schema
`alternating`, `slash` o `backslash`. Nel file YAML e in Streamlit
si configura tramite `genetic.diagonal_topology`.

Per una mesh triangolata (`grid=2`, barrel, dome e hypar) si usa
`genetic.diagonal_mask` in YAML o il controllo delle diagonali triangolari
in Streamlit. Le due modalità usano ordini diversi per i geni del riuso
e delle diagonali. Per continuare una run si deve riaprire la sua cartella
di output con il relativo `run_settings.json` o `config_used.yaml`.

In `unitled.py`, `grid=1` mantiene la griglia quadrangolare; `grid=2` genera
una triangolazione a diagonale singola per barrel, dome e hypar. Kiewitt
conserva la propria triangolazione nativa.

```python
grid = _batch_overrides.get("grid", 2)
genetic_diagonal_mask_enabled = _batch_overrides.get("genetic_diagonal_mask_enabled", True)
genetic_diagonal_symmetry = bool(_batch_overrides.get("genetic_diagonal_symmetry", True))
```

Il controllo delle diagonali e' attivo: il GA decide quali diagonali mantenere
nei candidati con riuso e continua a muovere i nodi. Nella barrel attuale ci
sono 32 variabili geometriche e 25 geni delle diagonali: 57 variabili totali.
`genetic_population=None` risolve automaticamente la popolazione a 10 volte
il numero delle variabili attive, quindi 570 individui; sono impostate
2 generazioni con campionamento iniziale LHS.

La fixed base viene caricata da `outputs_barrel`: conserva la griglia
quadrangolare senza diagonali e le sezioni archiviate. Non viene ricalcolata.
Il gate del riuso resta disattivato (`genetic_reuse_member_mask_enabled=False`):
tutte le aste presenti entrano nel matching e rimangono nuove se manca stock
compatibile. Non ci sono geni per l'accesso al matching.

Impostare `genetic_diagonal_mask_enabled=False` mantiene tutte le diagonali
nei candidati. Il controllo della loro presenza richiede `grid=2`.
Con `genetic_diagonal_symmetry=True`, un gene controlla una diagonale nel quarto
di riferimento e le sue tre copie speculari. Con `False`, ogni diagonale ha
un gene indipendente e la distribuzione può essere asimmetrica. La simmetria
degli spostamenti geometrici e le direzioni della mesh iniziale non cambiano.
Aste della griglia e del perimetro rimangono sempre presenti. Il modo interno
`genetic_diagonal_mask_mode` deriva automaticamente dal parametro booleano.

La generazione adatta il riferimento Grasshopper fornito dall'utente, senza
dipendenze da Rhino, in `triangulated_grid.py`:

1. Usa le suddivisioni della geometria del progetto. Le coordinate lungo arco
   vengono mantenute anche per la dome, mentre il riferimento GH usa livelli
   uniformi per quella geometria.
2. Inserisce gli assi X e Y tra i livelli se il numero di punti è pari, così
   nessuna maglia attraversa un piano di simmetria.
3. Genera una diagonale per maglia nel primo quarto e ne riflette la direzione
   negli altri tre, invece di ripetere la stessa pendenza ovunque.
4. Ritaglia ogni segmento sul contorno analitico: circonferenza per la dome,
   rombo per l'hypar, rettangolo per la barrel.
5. Crea i nodi delle nuove intersezioni con il bordo e ricostruisce il
   perimetro passando per tutti questi nodi. Le aste di bordo sono quindi
   effettivamente suddivise, e i nuovi nodi ricevono i vincoli appropriati.
6. Conserva tutti gli estremi nelle rispettive intersezioni: le aste della
   griglia e le diagonali possono raggiungere il bordo in punti differenti.
   Non aggiunge aste per farle convergere su un nodo comune. Solo le
   intersezioni geometricamente coincidenti condividono un nodo.

Le celle strutturali ritagliate sul bordo possono quindi essere poligonali.
Vengono suddivise in triangoli ausiliari solo per integrare i carichi: i lati
di questi triangoli non diventano aste, non sono geni del GA e non modificano
gli estremi delle aste esistenti. I DXF normalmente omettono queste superfici
ausiliarie, per non mostrare collegamenti che non esistono nel modello;
`export_load_faces=True` ne permette l'esportazione esplicita.

Non ci sono più X o nodi centrali artificiali. I nuovi punti sulla circonferenza
della dome hanno quota zero; quelli sul bordo dell'hypar hanno la quota della
superficie. Il bordo strutturale resta una poligonale che collega punti del
contorno analitico, con tratti rettilinei tra nodi consecutivi.

Le triangolazioni per le aree di carico coprono tutto il perimetro, comprese
le celle ritagliate, e rimangono fisse quando il GA spegne una diagonale.
Le aste fisiche usate da sezioni, peso, riuso, verifiche ed esportazioni
rispettano invece le diagonali effettivamente attive. Una mutazione geometrica
che inverte o annulla un triangolo viene rifiutata come geometria non valida.

Il cambio dalla precedente mesh a X modifica topologia e vettore dei geni:
per confronti e nuove ottimizzazioni vanno rigenerate le soluzioni.

Anche disattivare il controllo on/off cambia la dimensione del vettore del GA:
la nuova configurazione richiede una nuova run. Una run già avviata e i risultati
salvati mantengono la configurazione con cui sono stati generati; un override
batch/checkpoint esplicito a `True` mantiene attivo il controllo delle diagonali.

## Verifiche ed esempi

```powershell
.\.venv\Scripts\python.exe -m unittest test_genetic_diagonals test_triangulated_grid -v
.\.venv\Scripts\python.exe generate_initial_grid_examples.py
.\.venv\Scripts\python.exe reuse_genetic_loop_smoke_test.py --geom 2 --grid 2 --diagonal-mask --reuse-member-mask --nx 5 --ny 5 --B 12 --L 12 --population 2 --generations 1 --engine builtin --output-dir outputs_ai/clipped_single_dome_check
```

Le immagini, i PDF, i DXF e i dati delle tre mesh iniziali vengono salvati in
`outputs_ai/independent_boundary_examples`, con dettagli ingranditi del bordo
per dome e hypar.
