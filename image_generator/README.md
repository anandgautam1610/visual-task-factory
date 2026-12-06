# image_generator

Deterministic renderer for the benchmark scenes. See the main `README.md` for the full pipeline.

```bash
python image_generator/generator.py     # writes data/images/IMG_001..050.png and data/metadata/*.json
```

- 50 scenes, 512x512, shapes `circle` / `square` / `triangle`, colors red / blue / green / yellow / orange / purple.
- Difficulty cycles easy -> medium -> hard (3-5, 6-8, 9-12 objects).
- Every scene uses its own `random.Random(42 + index)`; output is identical on any OS (pixels and JSON content).
- Objects are separated by at least 10 px, so nothing is occluded.
- Metadata per object: `id`, `type`, `color`, `center`, `size` (bbox side), `bbox`.
