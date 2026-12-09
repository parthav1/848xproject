# Movement of objects outside the task

**Zero of 125 episodes ended with a non-target portable object more than 5 cm from its starting position.** There were 350 object–episode comparisons after excluding the intended objects and supports. The largest displacement was 1.13 cm, for the bowl during cheese-on-rack on official state 42. The native runner scored 116/125 task successes.

This diagnostic compares the horizontal position of each portable object's free-joint frame just before skill dispatch and after native terminal scoring. It covers the official LIBERO-PRO Goal/task runs with camera-guided skills on reset IDs 25–49. All five task files store terminal positions after the benchmark success read. Each starting position was reproduced from the hashed official reset, after the same 11 idle controls, using the same simulator position reader.

The metric counts an episode if any included object ends more than 5 cm horizontally from where it started. Bottle-in-bowl excludes both the bottle and its intended support. Plate-on-drawer excludes the plate, cheese-on-rack excludes the cheese, and stove-off includes all four portable objects. Fixed fixtures are outside this measurement. Rotation, vertical movement, contact without lasting displacement and mid-episode movement followed by recovery are outside the endpoint metric.

[Counts by task](summary.json) · [One row per episode](episodes.csv) · [Starting and final coordinates for every object](objects.csv)

To reproduce the diagnostic from the repository root, submit the CPU-only reset replay. Once the job completes, aggregate the starting coordinates and existing native terminal records.

```bash
sbatch results/score-improvement/audit/displacement/starts.sbatch
python results/score-improvement/audit/displacement/measure.py
```
