# Matching delle sezioni riusate

Il dimensionamento delle sezioni nuove usa S355 e `genetic_opt_dcr_limit = 0.8`.
Il candidato viene poi ricalcolato con le sostituzioni effettive: le aste rimaste nuove
usano S355, quelle riusate S275 (colonna `Grade` del database). Il limite DCR finale
del GA è `genetic_dcr_limit = 1.0`. Restano attivi anche i vincoli su spostamento,
buckling e Merchant–Rankine secondo le impostazioni di `unitled.py`.

Il gate del riuso è disattivato con `genetic_reuse_member_mask_enabled=False`:
tutte le aste vengono automaticamente considerate dal matching. Un'asta resta
nuova quando non viene trovato stock compatibile.

Impostando `genetic_reuse_member_mask_enabled=True`, il GA decide invece quali
aste possono entrare nel matching. Con gene 1/True si tenta
la sostituzione con stock compatibile; con gene 0/False l'asta resta nuova.
Se il matching non trova stock ammissibile, l'asta rimane comunque nuova.
Nessuna delle due scelte rimuove l'asta dal modello.

La modalità `genetic_reuse_member_mask_mode="symmetric"`, quando attiva, usa un gate
comune per ogni gruppo di aste speculari sui quarti, comprese le diagonali.
Il controllo della presenza delle diagonali e' attivo sui quarti speculari;
il GA continua anche a muovere i nodi. La fixed base archiviata in
`outputs_barrel` resta quadrangolare e senza diagonali.

Per ogni sostituzione il matching controlla:

- lunghezza disponibile e limite del taglio;
- area e inerzie Iy/Iz non inferiori alle richieste;
- It/J e Iw non inferiori alle richieste, con E e G comuni ai due acciai;
- capacità assiale A·fy e di taglio Av·fy, comprese le componenti direzionali;
- moduli elastici sui due assi e capacità flessionale W·fy, usando Wpl per le
  classi 1/2, Wel per la classe 3 e Weff per la classe 4;
- per il singolo angolare, entrambe le inerzie principali devono coprire
  l'inerzia massima richiesta.

Questi confronti sono filtri di sostituzione. La successiva analisi globale e le
verifiche EC3 sul modello misto restano necessarie; il filtro non costituisce
una verifica strutturale completa e non estende il supporto EC3 alla classe 4.

Le sezioni 4L usano Iy, Iz, Wel_y, Wel_z e aree di taglio coerenti con i rettangoli
delle fibre. Il materiale viene mantenuto anche nelle sezioni assemblate, nei
CSV esportati/ricaricati e nei due modelli a fibre Lobatto e HingeRadau. La
segnalazione dello snervamento nella pushdown usa fy/E per ciascun elemento,
salvo un `eps_lim` esplicito dell'utente.

Per le riusate di classe 3 si adotta la convenzione richiesta `Wpl_y = Wel_y`
e `Wpl_z = Wel_z`. Le sezioni L/2L/4L generate contengono questi valori e i
relativi alias; le verifiche applicano lo stesso fallback ai moduli mancanti
nelle sezioni di classe 3 ricaricate. La classe rimane 3. In questo modo vengono
calcolate anche le due verifiche combinate di instabilità N+M già implementate.

Con It imposto almeno pari alla sezione nuova, la sostituzione di tubolari chiusi
con angolari aperti può essere esclusa anche se area e inerzie flessionali sono
sufficienti. Un minor numero di sostituzioni è quindi possibile e atteso.

Per verificare le modifiche:

```powershell
.\.venv\Scripts\python.exe -m unittest test_reuse_matching test_genetic_diagonals test_triangulated_grid test_deformation_viewer test_saved_pareto_continue
```

Le valutazioni già salvate appartengono alle regole e ai materiali precedenti:
occorre rivalutarle per confrontarle con i risultati aggiornati. Eventuali
override batch o impostazioni ripristinate da un checkpoint conservano i loro
valori espliciti; i valori indicati sopra sono i default correnti di `unitled.py`.
