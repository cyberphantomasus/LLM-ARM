# Vendored: Franka Emika Panda from MuJoCo Menagerie

- Source: https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda
- Commit: `fb36886b3023db08c198264e1e9956ab202c3e3b` (2026-11-02)
- License: Apache-2.0, see [LICENSE](LICENSE)
- Copied unmodified: `panda.xml`, `assets/` (all 67 meshes `panda.xml` references),
  `LICENSE`, `README.md`, `CHANGELOG.md`
- Not copied: the MJX variants, `hand.xml`, `panda_nohand.xml`, Menagerie's
  `scene.xml` and `panda.png`

The tabletop scene (`../scene.xml`) includes `panda.xml` as-is. To update, copy
the same files from a newer Menagerie commit and change the hash above (the
test `test_vendored_menagerie_is_pinned` checks it).
