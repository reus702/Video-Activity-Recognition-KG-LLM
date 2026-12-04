# Esperimento storico con transizioni KnowRob

Il primo esperimento interrogava KnowRob per la proprietà
`preferredSuccessor`. Le due relazioni erano `PICK → INSERT` e
`REMOVE → PLACE`. Il codice cercava la finestra precedente più vicina
nella stessa registrazione, senza sovrapposizioni, e aggiungeva 0,02
al punteggio dell'azione favorita. Usava la predizione visiva della
finestra precedente anche quando quella finestra era priva di etichetta.

| Classificatore e split | Accuracy RGB → con bonus | Macro-F1 RGB → con bonus |
|---|---:|---:|
| Prototipi 10-shot su `hama1`, validazione, media di 10 seed | 33,91% → 34,07% | 29,95% → 25,16% |
| Classificatore addestrato su `hand`, validazione, epoca 3 | 95,87% → 95,87% | 96,16% → 96,16% |

Su `hand` il bonus è intervenuto in 1.025 finestre su 2.589 e non ha
cambiato la classe vincente. Gli artefatti storici sono
`outputs/knowrob_transition_evidence_guided.json`,
`outputs/experiments/reassemble_10shot_knowrob_validation/summary.json`
e `outputs/experiments/reassemble_hand_finetune/knowrob_metrics.json`.

Il codice e i comandi storici sono nella revisione Git `9b353f7`.
La live query fu eseguita con KnowRob 2 in WSL2 su Ubuntu 24.04 e
SWI-Prolog 9.0.4. La [variante 4](PIPELINE_TESI.md#2-regole-knowrob)
usa le sottoazioni predette e le loro sequenze per assegnare i bonus.
