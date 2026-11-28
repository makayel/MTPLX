# MTPLX sur un M3 Ultra 96 GB — liste des améliorations (Inkling 2 Mini)

Document de travail. Il recense, pour une machine **Apple M3 Ultra / 96 GB**, les
modifications possibles du moteur, du catalogue et de la documentation, en se
concentrant sur **Inkling 2 Mini** (les trois packs `Bare Speed`, `Optimized
Speed`, `Optimized Quality` et leurs siblings FP16).

Chaque item donne le fichier concerné, le changement envisagé, le gain attendu
et la façon de le prouver. Rien ici n'est activé sans receipt : la loi du repo
est fail-closed (`GroupRefused`, compteurs `fallback.*`, `_MEASURED_RANGES`
vides tant que rien n'est mesuré).

> Note d'exécution : le poste de développement est un **M5 / 32 GB (`Mac17,2`)**,
> pas un Ultra. Le code et les harnais de mesure peuvent s'écrire ici ; les
> receipts M3 Ultra doivent être produits sur la machine cible.

---

## 1. État des lieux : ce que le code sait d'un M3 Ultra aujourd'hui

| Fait | Valeur actuelle | Source |
|---|---|---|
| Classification de la puce | `m3` seulement : aucune classe Max/Ultra, aucune bande passante | `mtplx/hardware.py:105` (`classify_apple_silicon_generation`), `apps/MTPLXApp/Sources/MTPLXAppCore/Onboarding/ChipTier.swift:25` |
| GPU M3 Ultra | `applegpu_g15d` → génération 15, classe `d` (Ultra) | `mtplx/kernels/hc_verify_read.py:540-563` (`device_route`), `tests/test_nax_detect.py:48` |
| Bande passante déclarée | remplie uniquement pour `"m5 max"` (614) ; `None` ailleurs | `mtplx/hardware.py:262` |
| Lanes « tensor units » (GPU gen ≥ 17) | **désactivées** sur M3 Ultra | `mtplx/nax_detect.py`, `mtplx/models/inkling/fast/prompt_flash.py:905`, `prompt_gemm.py:110`, `prompt_experts.py:82`, `nax_profile.py`, `read.py:921` |
| Avertissement M3 Ultra | « should be treated as a high-bandwidth GPU path, not an M5 TensorOps path » — **écrit, jamais consommé** | `mtplx/hardware.py:239` |
| Géométrie KV d'Inkling | 24 layers, 4 layers globaux (5/11/17/23), 20 layers sliding (fenêtre 1024), 8 KV heads × 128 → **16 384 octets/token global**, ~84 MiB glissant | `mtplx/models/inkling/layout.py:63` (`cache_footprint`), `tests/test_inkling_mini.py:97` |
| Coût d'un contexte de 1 M tokens | ~16 GiB de KV + ~20–24 GiB de poids → **sous les ~72 GiB d'enveloppe moteur** d'une machine 96 GB | `mtplx/memory_plan.py:310` (`usable_engine_bytes`), CHANGELOG l.777 |
| Packs Inkling | 16.0 / 17.2 / 20.2 GB téléchargés, 18.2 / 19.9 / 23.5 GiB en pic | `README.md:137-139` |
| Ce qui est mesuré pour Inkling | **MacBook Pro M5 Max 128 GB uniquement** | `README.md:107`, `docs/releases/v2.13.0.md:27`, `benchmarks/results/` (que des bras `*m5max*`) |

Conclusion : Inkling 2 Mini est qualifié sur M5 Max, et l'M3 Ultra 96 GB est traité
comme un « m3 » générique, privé des lanes rapides et sans receipt propre.

---

## 2. Liste des modifications

### A. Reconnaissance matérielle de l'M3 Ultra (socle du reste)

1. **Bande passante et classe GPU** — `mtplx/hardware.py`
   - Remplir `memory_bandwidth_class_gb_s` pour la classe Ultra (819 GB/s) au lieu
     du seul `"m5 max"`.
   - Exposer `gpu_class` (`s` / `d`) et un booléen `is_ultra`, déduits de
     l'architecture Metal et non du nom commercial.
   - Conserver le nombre de cœurs GPU (80 sur l'Ultra) dans les faits utilisés par
     la politique, pas seulement dans le rapport.
   - Gain : les politiques par machine ont enfin une clé correcte pour l'Ultra.

2. **Transformer l'avertissement en politique** — `mtplx/hardware.py:239`
   - La phrase sur le « high-bandwidth GPU path, not an M5 TensorOps path » n'est
     lue par personne. En faire un objet de politique (`gpu_policy`) interrogé par
     les lanes Inkling et par le plan mémoire.
   - Gain : cohérence entre ce que le diagnostic dit et ce que le moteur fait.

3. **Couverture CI** — `mtplx/diagnostics.py:69`
   - `preview_test_targets` contient déjà `"M3 Ultra / Mac Studio"`, mais aucun
     runner ne le sert. Ajouter un job self-hosted, ou à défaut un job de
     répétition générale avec `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`
     (`mtplx/nax_detect.py:36` : l'M3 Ultra emprunte alors le chemin M1–M4).
   - Gain : les portes M3 Ultra sont testées, pas seulement promises.

### B. Lanes Inkling refusées faute d'unités tensorielles (gain de vitesse le plus direct)

4. **Profil RC6 `rel @ rel_basis`** — `mtplx/models/inkling/fast/nax_profile.py`
   - Aujourd'hui `fallback.nax_profile.no_matrix_units` : 48 launches par
     step d'un token retombent sur le produit MLX.
   - Écrire une variante **simdgroup-matrix pour gen 15** (forme `steel/gemm`
     pré-NAX) prouvée bit-à-bit contre le produit de la bibliothèque, ou autoriser
     la forme existante après preuve sur `g15d`.
   - Gain : suppression d'une partie des launches de la boucle de décodage.

5. **Attention de prompt « one-launch » (lane P2)** — `fast/prompt_flash.py:639`
   (`runs_here`), `:675` (`proven`), `fast/prompt_route.py:132` (`flash_attention_on`)
   - Réservée aux GPU à unités tensorielles. `prompt_flash.proven()` permet déjà
     une route non-tensor qualifiée : ajouter une **qualification M3 Ultra**
     (A/B 4k / 16k / 64k, KL par pack, refus comptés).
   - Gain : largeur de lecture 2 048 → 4 096 lignes, plus de plans de biais/masque
     écrits en préfill.

6. **Produits de prompt et experts de prompt** — `fast/prompt_gemm.py:110`,
   `fast/prompt_experts.py:82`
   - Tous deux gateés `nax_detect`. Porter leurs homologues « library bits » sur
     gen 15. Précédent interne à suivre : `mtplx/deepseek_v4_attn_proj_wide_m3.py`
     et `scripts/deepseek_v4_attn_proj_wide_m3_guarded.py` font exactement ce
     bracket pour une autre famille.
   - Gain : préfill MoE fusionné sur l'Ultra au lieu du chemin MLX stock.

7. **Produits lus dans `read.py` / `library_gemm.py`** — `fast/read.py:921`,
   `fast/library_gemm.py:117`
   - La condition `gpu_generation() < 17` coupe des lances qui n'ont rien à voir
     avec les unités tensorielles (large gemv, produits matriciels). La porte
     devrait être **gated par classe GPU et par mesure**, pas par génération seule :
     l'Ultra à 819 GB/s n'a rien d'un M3 Max 40 cœurs.
   - Gain : lanes de lecture déjà écrites, simplement mal refusées.

### C. Largeurs de prefill pour une machine à forte marge

8. **Largeurs de lecture du prompt** — `fast/prompt_route.py:59-74`
   - `WIDE_ROWS = 2048`, `WIDE_ROWS_FLASH = 2048`, `WIDE_PROMPT_TOKENS = 18 432`,
     `WIDE_HEADROOM_BYTES = 12 GiB` : calibrés sur des receipts M5 Max, et le
     commentaire dit explicitement « rien au-delà de 16K n'est mesuré ».
   - Ajouter un **bracket M3 Ultra** : autoriser 4 096 lignes et remonter le
     plafond de prompt où la marge de la machine le permet (96 GB − ~20 GiB de
     poids ≫ 12 GiB exigés).
   - Gain : préfill plus rapide sur les prompts de 16k–100k, typiques des agents.

9. **Politique de remise en mémoire des visits** — `fast/prompt_route.py:92`
   (`visit_handover_policy`)
   - Gen ≤ 14 : flush synchrone tous les 1–2 visits (#422, empilement de command
     buffers sur desktop). Gen 15/16 : asynchrone tous les 2/4.
   - Un dual-die Ultra (`g15d`) ressemble peut-être davantage à un ≤ 14. Ajouter
     une branche `klass == "d"` **après A/B**, pas avant.
   - Gain : supprime les trous de plusieurs secondes dans un préfill long.

10. **Plafond de décodage dense** — `mtplx/generation.py:2619`
    (`_dense_decode_max_context`, mode `auto`)
    - Avec la géométrie Inkling dérivée du `config.json` (16 384 o/token global)
      et `MTPLX_DENSE_DECODE_RAM_PERCENT` à 15 %, une machine 96 GB obtient
      ≈ 880 k tokens : à calibrer par classe de machine, avec l'annonce de boot
      explicite plutôt que le plancher historique 131 072.
    - Gain : le 1 M tokens devient un réglage défendable au lieu d'un coin de code.

### D. Contrôleur de profondeur de draft : des constantes venues du M5

11. **Bandes de plausibilité des coûts de round** — `fast/decoder.py:313-317`
    - `PLAUSIBLE_FIRST_MAX = 2.0`, `PER_PROPOSAL_BAND = (0.10, 0.30)`,
      `FIXED_SHAPE_PER_PROPOSAL = 0.2` viennent des charges M5 (« 0.25 sur Bare
      Speed, 0.17 sur le pack natif »).
    - Sur un Ultra, dont le ratio bande passante / calcul est différent, la table
      de warm-up risque d'être **refusée** → repli silencieux sur la forme fixe →
      mauvaises profondeurs choisies à chaque round. Mesurer les bandes par pack
      sur l'Ultra et les rendre dépendantes de la classe GPU.
    - Gain : c'est l'item le plus rentable en tok/s, et le seul qui se casse en
      silence.

12. **Contrôle de table en session réelle** — `fast/decoder.py` (`DepthTableCheck`,
    300 rounds, `OFF_BY 0.25`)
    - Exposer son rapport dans `mtplx doctor` / `/health` pour une machine M3 Ultra,
     afin que l'item 11 se valide sur des sessions servies, pas sur un banc.

13. **Tête de vocabulaire quantifiée pour le draft** — `mtplx/models/inkling/draft.py:13`
    (`MTPLX_INKLING_DRAFT_HEAD_BITS`, 4/6/8, éteinte « parce qu'elle utilise de la
    mémoire en plus », `docs/releases/v2.13.3.md:56`)
    - Sur 96 GB la place est là : candidate à une activation par défaut conditionnée
      à la RAM disponible, après A/B sur le taux d'acceptation et le tok/s.

### E. Fenêtre de contexte et politique de packs à 96 GB

14. **Ordre de recommandation du catalogue** — `mtplx/model_catalog.py:777`
    (`recommended_catalog_ids`), relocation du trio Inkling en `:835-882`
    - À partir de 48 GiB, le trio Inkling est relégué **en fin de liste**. Sur 96 GB
      les trois packs tiennent (18.2 / 19.9 / 23.5 GiB) avec 1 M tokens.
    - Promouvoir le trio sur ≥ 96 GiB, et **passer `Optimized Quality` premier**
      (le conseil « vitesse d'abord » a du sens à 24–32 GB, pas à 96 GB).
    - Gain : sur la machine visée, l'utilisateur reçoit le pack le plus fidèle au
      lieu du plus petit.

15. **Fenêtre par défaut** — `mtplx/backends/descriptors.py:1080`
    (`ContextWindowPolicy(maximum=1_048_576, default=32_768)`)
    - Proposer un défaut dérivé de la machine (par exemple 262 k sur 96 GB) plutôt
      qu'un plat 32 768, en cohérence avec `mtplx/server/served_window.py` et le
      machine fit (`openai.py:3472`).
    - Gain : le 1 M tokens devient utilisable sans `--context-window` manuel.

16. **KV quantifié sur les layers globaux** — `mtplx/backends/descriptors.py:1078`
    (`INKLING_DESCRIPTOR.kv_quant_policy = KVQuantPolicy(supported=False)`)
    - Un KV 8-bit sur les **4 seuls layers globaux** divise par deux le coût du
      1 M tokens (16 GiB → 8 GiB) sans toucher les 20 layers sliding, déjà bornés
      à la fenêtre 1024.
    - Gain : le changement de capacité le plus rentable pour un 96 GB ; contrôle KL
      à publier avec.

17. **Plafonds mémoire et wired** — `mtplx/memory_plan.py`, `mtplx/server/openai.py:3119-3130`
    - Sur 96 GB : enveloppe moteur ≈ 72 GiB (75 %, réserve macOS `RAM/8` = 12 GiB),
      wired par défaut 57.6 GiB, limite wired stock macOS ≈ 72 GiB (CHANGELOG l.777).
    - Pour du 1 M tokens : recalculer `default_wired` par classe de machine et rendre
      l'étape `sudo sysctl iogpu.wired_limit_mb` actionnable depuis l'app plutôt que
      perdue dans un log de démarrage.
    - Gain : évite le « model ran with none of its memory wired » sur les longues
      sessions.

18. **Session bank et palier SSD** — `mtplx/cache_bank/cold_tier.py` (déjà Inkling),
    `mtplx/memory_plan.py:76-77` (`BANK_CAP_BYTES = 48 GiB`), plafond de snapshot
    par session = deux tiers du bank
    - Vérifier et, si besoin, dimensionner un budget M3 Ultra pour une conversation
      à 1 M tokens, et traiter le défaut connu : une conversation n'atteint le cache
      SSD que quand la session marque une pause (`docs/releases/v2.13.0.md:161-162`).

### F. Packs Inkling spécifiques mesurés sur Ultra

19. **Recettes Forge non publiées** — `mtplx/commands/forge_inkling.py:53-57`
    (`bare-speed-affine`, `bare-speed-mxfp8`, `bare-speed-nvfp4w`, `speed-affine`,
    `speed-nvfp4w`)
    - Sans unités tensorielles, le produit NVFP4 affine est typiquement plus lourd
      que sur M5. **Bâtir et mesurer `bare-speed-mxfp8` et `speed-nvfp4w` sur
      l'Ultra** ; si l'un gagne, l'ajouter au catalogue comme pack « Ultra / 96 GB ».
    - Gain : un pack dont la recette est choisie pour le GPU de la machine, pas pour
      le dernier né.

20. **Pack haute fidélité pour 96 GB**
    - Avec ~20 GiB utilisés sur ~72 GiB disponibles, une variante à experts 8-bit
      (poids officiels + attention et tête en 8-bit) tient largement. À chiffrer :
      tok/s, pic mémoire, KL contre le pack officiel.

### G. Thermique : un Mac Studio, pas un portable

21. **Détection et courbe de ventilation** — identifiants en `mtplx/thermal.py:1545-1565`,
    `is_desktop_mac()` en `:1615`, courbes `_DESKTOP_STEPS` / `_LAPTOP_STEPS` en `:1735-1736`
    - `_DESKTOP_MAC_MODELS` est une liste fermée d'identifiants `Mac16,x` : vérifier
      / ajouter l'identifiant exact du Mac Studio M3 Ultra, sinon on retombe sur la
      sonde de batterie interne (`_has_internal_battery`) — ça marche, mais ça ne
      distingue pas un Studio d'un Mac mini.
    - Deux profils seulement (`_DESKTOP_STEPS`, `_LAPTOP_STEPS`) : donner une courbe
      par modèle pour l'Ultra 80 cœurs.
    - Les mentions « macOS thermal pressure nominal / moderate » des receipts Inkling
      viennent d'un MacBook Pro M5 Max : elles ne transfèrent pas à un Studio.

22. **Vérification `mtplx fan` sur Studio**
    - Repasser les correctifs 2.13.3 (détection desktop, course entre
      `end_request` et un pas de `SmartFanController` en vol, vérification RPM CLI)
      sur la machine cible, receipts à l'appui (ledger `mistakes/` : « fans sat
      pinned at max over an idle machine »).

### H. Preuves, receipts et documentation

23. **Bras de benchmark M3 Ultra** — `benchmarks/results/` (aujourd'hui : que des
    `*m5max*`)
    - Ajouter `auto-policy-m3ultra-96k.json`, `prefill-diagnostic-m3ultra-local-*`,
      des brackets 4k / 16k / 64k / 256k / 1M, et un script dédié sur le modèle de
      `scripts/deepseek_v4_attn_proj_wide_m3_arms.sh` + `_guarded.py`.

24. **Portes de qualification de l'attention de préfill** —
    `mtplx/models/inkling/attention.py:26` (`_PREFILL_TRIAL_DEVICE`), `:38`
    (`_MEASURED_RANGES`), porte consommée en `:205`
    - `_PREFILL_TRIAL_DEVICE = ("Apple M5 Max", "applegpu_g17s", "27.0.1", "0.32.2")`
      et `_MEASURED_RANGES = {}` : sans entrée M3 Ultra, **aucune expérience de
      produit d'attention n'est autorisée** sur cette machine, y compris
      `MTPLX_INKLING_ATTEND_C` (dont le coût annoncé, 2.2 ms par pas à 64 000
      tokens, est un chiffre M5).
    - Ajouter le tuple Ultra et les plages qualifiées pack par pack.

25. **Tests de garde** — `tests/`
    - Les portes `m3` existent pour DeepSeek / Qwen4
      (`tests/test_deepseek_v4_attn_proj_wide_m3_bracket.py`), aucune pour Inkling.
      Ajouter `tests/test_inkling_m3_ultra_*.py` : portes fail-closed, compteurs de
      fallback, verdicts `device_route()`.

26. **Ligne M3 Ultra dans la documentation** — `README.md:119-133`,
    `docs/releases/v2.13.0.md:36-50`
    - Le tableau Inkling n'a qu'une ligne générique « M3, M4 ou M5 » et toutes les
      vitesses viennent du M5 Max. Ajouter une ligne M3 Ultra 96 GB mesurée : tok/s
      de décode, tok/s de préfill, premier token, pic mémoire, 1 M tokens.

27. **Adjacent, même machine : le read hyper-connection** —
    `mtplx/kernels/hc_verify_read.py:49` (docstring) et `:540` (`device_route`)
    - « An M3 Ultra keeps the stock chain until it is measured » : `device_route()`
      refuse toute Ultra de génération < 17 alors que MLX sert déjà ses projections
      2–15 lignes en wide gemv à partir de gen 15. Un bracket M3 Ultra débloquerait
      ce read fusionné (97 reads par forward de verify) pour Flash-Next sur la même
      machine.

---

## 3. Ordre d'exécution proposé

| Phase | Items | Nature | Gain attendu |
|---|---|---|---|
| 1 — Sécurité, faible risque | 1, 2, 3, 14, 15, 21, 26 | Détection, catalogue, docs | L'Ultra devient une machine reconnue ; pack et fenêtre de contexte justes à 96 GB |
| 2 — Largeurs et mémoire | 8, 10, 17, 18, 23 | Préfill, plafond dense, wired, bank | Longues sessions mesurées et dimensionnées pour 96 GB |
| 3 — Vitesse de décodage | 9, 11, 12, 13 | Contrôleur de profondeur, remise en mémoire | Tok/s : corrige le seul repli silencieux du moteur Inkling |
| 4 — Lanes fusionnées | 4, 5, 6, 7, 24, 25 | Kernel gen 15 | Préfill et décodage au-dessus du chemin MLX stock |
| 5 — Capacité et packs | 16, 19, 20, 27 | 8-bit KV, packs Ultra, read fusionné | 1 M tokens confortable, packs publiés pour l'Ultra |

**Règle transversale** : aucune lane activée sans preuve. Chaque item de la
phase 4 arrive avec son harnais de mesure (comparaison bit-à-bit contre le
chemin stock, compteurs `fallback.*`, refus imprimés dans `/health` et
`mtplx doctor`) avant toute activation par défaut.

---

## 4. Annexes

### 4.1 Boutons de réglage pertinents pour un M3 Ultra

| Variable | Effet | Fichier |
|---|---|---|
| `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` | fait emprunter à cette machine le chemin M1–M4 (répétition générale) | `mtplx/nax_detect.py:36` |
| `MTPLX_INKLING_NAX_PROFILE=0` | coupe le lane RC6 | `fast/nax_profile.py:71` |
| `MTPLX_INKLING_PROMPT_FLASH` | lane P2, attention de prompt one-launch | `fast/prompt_flash.py` |
| `MTPLX_INKLING_PROMPT_FAST` (`chunk`, `experts`, `invariant`) | largeurs de lecture du prompt | `fast/prompt_route.py:30` |
| `MTPLX_INKLING_PROMPT_SYNC=1` | remet les waits dans le forward (comparaison A/B) | `fast/prompt_route.py:82` |
| `MTPLX_PREFILL_CHUNK_SIZE` | largeur de chunk imposée par l'opérateur | `mtplx/generation.py:1089` |
| `MTPLX_INKLING_DEPTH` (`auto` = choix de profondeur par round, sinon valeur épinglée) | contrôle du contrôleur de profondeur (bracket de mesure) | `mtplx/models/inkling/__init__.py:6-13`, `mtplx/backends/descriptors.py:1077` (`DraftSemantics`, défaut 3, bornes 1–7) |
| `MTPLX_INKLING_DRAFT_HEAD_BITS` (4/6/8) | tête de vocabulaire quantifiée pour le draft | `mtplx/models/inkling/draft.py:13` |
| `MTPLX_INKLING_ATTEND_C=1` | attention de décodage réordonnée (change l'arrondi) | `fast/attend.py:945` |
| `MTPLX_INKLING_TEST_THREADGROUP_LIMIT` | provoque les refus de threadgroup d'un GPU absent | `mtplx/models/inkling/launch_limits.py:44-48` |
| `MTPLX_MEMORY_LIMIT_BYTES`, `MTPLX_WIRED_LIMIT_BYTES`, `MTPLX_ALLOW_SWAP` | enveloppe allocator, cap wired, levée du machine fit | `mtplx/server/openai.py:3080-3095` |
| `MTPLX_DENSE_KV_BYTES_PER_TOKEN`, `MTPLX_DENSE_DECODE_RAM_PERCENT` | géométrie et plafond du décodage dense | `mtplx/generation.py:2641-2648` |
| `MTPLX_QWEN4_HC_VERIFY_READ=0` | rollback du read hyper-connection | `mtplx/kernels/hc_verify_read.py:69` |
| `MTPLX_DESKTOP_MAC` | force la classification desktop pour la ventilation | `mtplx/thermal.py:1617` |

### 4.2 Ordre de mesure recommandé sur l'Ultra

1. État de référence : `mtplx serve --model Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality`
   (et Bare Speed), 4k / 16k / 64k / 256k, préfill, premier token, tok/s de décodage,
   pic mémoire, pression thermique relevée à chaque bras.
2. Table de rounds : lire `one_row_ms`, `per_proposal_ms`, `refused` dans `/health`
   → décide l'item 11.
3. Largeurs : A/B 512 / 2 048 / 4 096 lignes (`MTPLX_INKLING_PROMPT_FAST`,
   `MTPLX_PREFILL_CHUNK_SIZE`) → décide l'item 8.
4. Handover : A/B `MTPLX_INKLING_PROMPT_SYNC=1` sur un prompt 64k → décide l'item 9.
5. Lanes : `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` et lecture des compteurs
   `fallback.*` → décide les items 4 à 7.
6. Capacité : fenêtre 1 M tokens explicite, observation du wired refusé par macOS
   → décide les items 16, 17 et 18.

### 4.3 Ce qui n'est pas en cause

- La géométrie de cache d'Inkling est déjà conçue pour le long contexte : seuls les
  4 layers globaux croissent avec le contexte, les 20 layers sliding sont bornés à
  1024 (`mtplx/models/inkling/layout.py:63`).
- Les pics mémoire des packs (18.2 / 19.9 / 23.5 GiB) ne sont pas la contrainte sur
  96 GB : la contrainte est le wired macOS et les largeurs de prefill.
- Les packs FP16 sont une politique M1/M2 (`INKLING_LEGACY_OFFER`) : un M3 Ultra doit
  rester sur les packs modernes.
