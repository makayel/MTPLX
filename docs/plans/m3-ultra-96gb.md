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
| GPU M3 Ultra | `applegpu_g15d` → génération 15, classe `d` (Ultra) — **vérifié sur la machine** (§5.5) | `mtplx/kernels/hc_verify_read.py:540-563` (`device_route`), `tests/test_nax_detect.py:48` |
| Bande passante déclarée | était remplie uniquement pour `"m5 max"` (614) ; `None` ailleurs — **résolu par la lane**, §5.1 | `mtplx/hardware.py:262` |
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
   - Conserver le nombre de cœurs GPU dans les faits utilisés par la politique (60 sur
     l'Ultra de `studio01`, mesuré §5.5 — et non 80 comme écrit plus haut), pas seulement
     dans le rapport.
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
| `MLX_METAL_GPU_ARCH=applegpu_g15d` | **fait déclarer à MLX un GPU d'M3 Ultra** : `gpu_architecture()` répond `applegpu_g15d` et `nax_available()` répond « pas d'unités tensorielles », sur n'importe quel Mac. Lu à l'initialisation du device Metal : à poser **avant** que MLX touche le GPU, donc dans un interpréteur neuf (voir §5.2) | `mtplx/nax_detect.py`, `mtplx/gpu_policy.py` |
| `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` | fait emprunter à cette machine le chemin M1–M4, **sans changer l'architecture déclarée** (répétition de la route, pas de la machine) | `mtplx/nax_detect.py:36` |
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

---

## 5. Avancement — 2026-11-28, branche `refactor/ink2-m3ultra`

### 5.1 Écrit et prouvé (sur ce poste M5, sans aucun claim Ultra)

| Item | Ce qui a été fait | Preuve |
|---|---|---|
| 1, 2 | `mtplx/gpu_policy.py` : génération et classe lues de l'architecture Metal (`applegpu_g15d`), variante `d` = Ultra, règle des unités tensorielles miroir de `nax_detect`, désignation de puce, cœurs GPU. `inspect_hardware()` porte `gpu_policy`, `gpu_variant`, `gpu_is_ultra`, `gpu_high_bandwidth`, les provenances, et remplit `memory_bandwidth_class_gb_s` pour un M3 Ultra (819, marqué `published`). La phrase de 2.10 est maintenant produite par la politique. | `tests/test_gpu_policy.py`, `tests/test_m3_ultra_hardware.py`, garde sans MLX dans `tests/test_no_mlx_imports.py` |
| 3 | Le job `m3-ultra-rehearsal` de `.github/workflows/ci.yml` sert enfin la cible « M3 Ultra / Mac Studio » de `preview_test_targets`, **sans runner self-hosted et sans prétendre qu'un Ultra existe** : il nomme le GPU à MLX et vérifie que chaque porte refuse. | le job ; tous ses tests passés localement sous la répétition |
| 12 | `/health` (`inkling_fast`) porte la machine qui a prix la table de profondeurs (`machine_facts`) **à côté** des constantes de plausibilité qui l'ont jugée (`round_cost_band`), avec le verdict `DepthTableCheck` : une receipt Ultra s'écrit depuis des sessions servies. | `tests/test_inkling_depth_table_receipt_fields.py` |
| 25 | `tests/test_inkling_m3_ultra_rehearsal.py` épingle l'état présent, fail-closed, sur un GPU déclaré Ultra : `device_route` refuse par classe (27) ; `product_tiles` decline par raison (6, 7) ; le lane RC6 decline **compté** (`fallback.nax_profile.no_matrix_units`) avec bits identiques au chemin stock ; aucune expérience de produit d'attention n'autorisée (`_MEASURED_RANGES` vide, identité ≠ `_PREFILL_TRIAL_DEVICE`) (24) ; la génération 15 est prix sur le budget M3/M4, pas M1/M2 (9). | ce fichier, exécuté dans un interpréteur neuf |
| 27 | Le refus du read hyper-connection sur un Ultra de génération < 17 est testé et non plus seulement écrit dans la docstring ; le test de répétition de `tests/test_hc_verify_read.py` répond juste pour les deux répétitions (`g16s` servi, `g15d` refusé). | `tests/test_hc_verify_read.py` |

### 5.2 Trois faits mesurés ce jour

1. **La lettre de variante ne sépare pas un Max d'une part de base.** Ce poste (M5, 10 cœurs)
   rend `applegpu_g17g` alors que les receipts Inkling du repo disent `applegpu_g17s` pour un
   M5 Max. Indexer la bande passante sur `(génération, variante)` aurait attribué 614 GB/s à un
   M5 de base : `PUBLISHED_MEMORY_BANDWIDTH_GB_S` est clé sur la **désignation exacte**
   (`m3 ultra`, `m5 max`) et une puce nommée sans son mot de classe ne reçoit rien.
2. **`MLX_METAL_GPU_ARCH` est lu à l'initialisation du device Metal.** Toucher le GPU d'abord,
   poser la variable ensuite : rien ne change. Une répétition d'M3 Ultra ne peut donc pas être
   un `monkeypatch` dans un processus qui a déjà utilisé le GPU — elle se fait dans un
   interpréteur neuf (le test de répétition et le job CI font ainsi).
3. **Les deux boutons ne sont pas interchangeables.** `MLX_METAL_GPU_ARCH` change ce que la
   machine *déclare* (et ce que voient les portes qui miroitent MLX) ;
   `MTPLX_FORCE_GPU_FAMILY_FALLBACK` ne change que la *route* et laisse l'architecture déclarée.
   Répéter un Ultra demande le premier.

### 5.3 Attendu sur la machine cible (des receipts, pas du code)

| Item | À produire sur l'Ultra | Où ça atterrit |
|---|---|---|
| 11 | `one_row_ms`, `per_proposal_ms`, refus et `ratio` par pack, lus dans `/health` en sessions servies — **avec `MTPLX_INKLING_DEPTH=auto`**, seule condition où le contrôle observe (§5.5) | bandes par classe GPU dans `fast/decoder.py` |
| 8 | A/B 512 / 2 048 / 4 096 lignes à 16k et 64k | bracket Ultra dans `prompt_route.py` |
| 9 | A/B `MTPLX_INKLING_PROMPT_SYNC=1` à 64k : une part dual-die (`g15d`) relève-t-elle du ≤ 14 ? | `visit_handover_policy` |
| 21 | `sysctl -n hw.model` du Studio M3 Ultra. `Mac16,7` et `Mac16,8` sont aujourd'hui dans la **liste des portables** de `mtplx/thermal.py` et rien dans le repo ne nomme l'identifiant du Studio M3 Ultra : à vérifier sur la machine, pas à deviner. | `_DESKTOP_MAC_MODELS`, courbe par modèle |
| 24 | le tuple `("Apple M3 Ultra", "applegpu_g15d", macOS, MLX)` et les plages qualifiées pack par pack | `attention._MEASURED_RANGES` |
| 14, 15, 16, 17, 18 | pics mémoire, wired refusé par macOS, KL par pack, 1 M tokens | catalogue, `descriptors.py`, `memory_plan.py` |
| 19, 20 | `bare-speed-mxfp8` et `speed-nvfp4w` bâtis et mesurés sur l'Ultra | catalogue, recettes Forge |

### 5.4 Harnais de mesure

`scripts/inkling_m3_ultra_*` : bras de référence (les trois packs, 4k / 16k / 64k / 256k), puis un
bouton par bras dans l'ordre du §4.2, receipts JSON portant les champs qu'une claim exige
(matériel, modèle, quantification, sampler, nombre de tokens, profil, mode ventilation, date,
commit) **plus** le bloc `gpu_policy`, la bande de coût de round que `/health` imprime et les
compteurs `fallback.*`. Écrit pour être exécuté sur l'Ultra : aucune receipt de ce poste ne
s'appelle mesurée.

### 5.5 La machine cible, mesurée — 2026-11-28, `studio01.opstty.io`

Serveur Inkling démarré depuis le checkout de la lane (`PYTHONPATH=lane`, venv 2.13.3 de la
machine, extension native de l'installation 2.13.3), deux prompts servis, puis redémarrage à
l'identique du serveur de production (capture préalable de son `argv`, restauration vérifiée par
`/health`). Receipt : `benchmarks/results/inkling-roundcost-m3ultra-96g-20261128.json`.

| Fait | Valeur mesurée | Ce que ça règle |
|---|---|---|
| Identité | `Apple M3 Ultra`, `hw.model` **`Mac15,14`**, 60 cœurs GPU (et non 80), 96 GiB, macOS 27.0, MLX 0.32.2 | item 1 (l'énoncé disait 80 cœurs) |
| GPU | `applegpu_g15d`, classe `d`, `gpu_policy` : Ultra-class, **pas d'unités tensorielles**, 819 GB/s publié | items 1 et 2, validés sur la machine et non plus en fixture |
| Ventilation | `Mac15,14` est **déjà** dans `_DESKTOP_MAC_MODELS`, `is_desktop_mac()` True | item 21 : l'identifiant n'est pas un trou ; il ne reste que la courbe par modèle |
| Enveloppe | `max_recommended_working_set_size` = 83 494 174 720 o = **77,76 GiB** | item 17 : l'enveloppe n'est plus une déduction (75 %), c'est un plafond déclaré par MLX |
| Coûts de round | `one_row` 25,15 ms ; rounds programmés 42 / 49 / 55 / 64 / 68 / 81 / 87 ms ; table retenue 25,0 → 88,0 | item 11 |
| Verdict de bande | 1ʳᵉ proposition = **1,71**× le round une-ligne (plafond 2,0) ; chaque proposition suivante = **0,298** de ce round (bande 0,10–0,30) | item 11 confirmé : la bande n'est pas confortable, elle est **saturée** — 0,7 % de marge avant refus silencieux de la table et repli sur la forme fixe |
| Declines comptés | `fallback.nax_profile.no_matrix_units` = **21 367** sur deux requêtes | items 4 à 7 : le lane RC6 est écrit et refusé 21 367 fois sur cette machine |
| Débit | 36,01 tok/s de décodage à 4 931 tokens de prompt, 33,66 à 19 675 ; préfill 446,8 / 434,6 tok/s ; pic 18,60 / 21,07 GiB | item 26 (première ligne M3 Ultra), item 18 |
| Profondeur servie | `mtp_depth` 3, `inkling_depth_policy` `default` ; 177/371 puis 203/431 drafts acceptés | item 13 |

**Deux défauts révélés par la machine, à traiter avant toute claim :**

1. `depth_table_check` rapporte `rounds: 0` après ~1 700 rounds réellement servis : **ce
   n'est pas un défaut**, c'est la condition de l'item 12. Le contrôle n'est nourri que quand
   le contrôleur de profondeur existe (`generation.py:589-594`, `table_check.observe` sous
   `if depth_control is not None`), donc seulement avec `MTPLX_INKLING_DEPTH=auto` (les requêtes
   servies portaient `inkling_depth_policy: default`, profondeur épinglée à 3). La receipt de
   l'item 11 exige donc un bras **`MTPLX_INKLING_DEPTH=auto`** — le harnais en a un ; la prochaine fenêtre de mesure doit
   l'exécuter en premier.
2. `/health` annonce `model: mtplx-qwen36-27b-native-mtp` alors que le serveur sert le pack
   Inkling (`model_path` = pack Inkling, `backend_id: inkling2_loop`). Un champ `model` —
   obligatoire dans une receipt — ne peut pas être lu depuis `/health` sur cette machine.
3. Le pack présent sur l'Ultra est un artefact **forgé localement** (`artifact_role:
   forge-local`, forgé 2026-11-22 sous 2.13.0, `published_to_hf: null`) : les chiffres ci-dessus
   appartiennent à l'empreinte de ce pack, pas au pack du catalogue (item 24 lie la qualification
   à cette empreinte).

**Contrainte d'environnement découverte :** `pypi.org` et `github.com` ne sont pas joignables de
l'Ultra (Hugging Face et raw.githubusercontent oui) — pas de `pip install`, donc pas de runner
GitHub Actions self-hosté sur cette machine en l'état. La validation y tourne par exécution
directe des sondes (celle du job CI, rejouée sans le bouton de répétition, dit exactement ce que
la machine réelle dit).

### 5.6 Prendre une fenêtre de mesure sur studio01 : ce qui a été faux, ce qui est vrai

`/Library/LaunchDaemons/io.opstty.mtplx.plist` : **`Label io.opstty.mtplx`, `RunAtLoad`,
`KeepAlive = true`**, `mtplx serve --host 0.0.0.0 --port 8000
--model Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed --profile sustained --fan-mode default`,
venv `/opt/homebrew/var/mtplx/venv-2.13.3`. C'est un service système, pas un process lancé à la
main.

Mesuré le 2026-11-28 : `kill -TERM` ne l'arrête pas, launchd le relance en quelques secondes.
Les premières fenêtres ont donc mesuré **avec le modèle de production résident** — `macmon`
lisait 38 Go de mémoire GPU pendant un bras Inkling à 19 Go. Les receipts sont inutilisables pour
un taux, et le harnais l'a dit de lui-même (`verdict.eligible: false`). Une fenêtre propre parle à
launchd, pas au process :

```sh
sudo launchctl bootout system/io.opstty.mtplx                     # la fenêtre est ouverte
# … mesures …
sudo launchctl bootstrap system /Library/LaunchDaemons/io.opstty.mtplx.plist
launchctl print system/io.opstty.mtplx | head -20                 # restitution vérifiée
```

À ne pas refaire :

- Rejouer `ps -o command=` pour restituer le daemon **ne marche pas** : `ps` rend le chemin résolu
  de l'interpréteur (`/opt/homebrew/Cellar/python@3.13/.../Python`), qui ne connaît pas `mtplx` ;
  seul `/opt/homebrew/var/mtplx/venv-2.13.3/bin/python` le résout. Le script de restitution de la
  machine est corrigé.
- Un contrôle de santé à `ok: true` ne prouve pas que c'est la fenêtre qui a relancé le service :
  la fenêtre 2 s'est annoncée « restaurée » alors que son propre script échouait en
  `ModuleNotFoundError` et que launchd avait déjà tout relancé.
- Sonde thermique sans sudo sur ce Studio : `macmon pipe --samples 1 --soc-info` (températures de
  die, RPM des deux ventilateurs, pression mémoire, mémoire GPU résidente).
  `mtplx.thermal.soc_temperature_c()` répond `ok: False` ici faute de ThermalForge ou TG Pro, ce
  qui rendait le `cooldown` sensorless et les bras inaptes à un verdict.
- Une largeur de prompt ne s'estime pas depuis un bloc : les blocs de remplissage sont identiques
  et le tokenizer fusionne à leurs frontières (144 tokens pour le premier bloc, 78 par bloc sur
  114, bras servi à 8 845 tokens au lieu de 16 384). Le harnais calibre sur deux largeurs servies
  plus une vérification, et le prompt de calibration porte une marque absente du prompt de bras —
  sinon la calibration banquifie le préfill froid que le bras doit mesurer.

### 5.7 Le débit : la lecture appairée annule la lecture en table

Quatre passes du ladder (`scripts/inkling_m3_ultra_decode_ladder.py`), même machine, prompt de
4 096 tokens déjà en banque, réponse de 128 tokens, sampler du modèle (température 1,0),
Optimized Speed forgé localement.

Passes 1-3, chaque configuration = un boot dans l'ordre de la table, état thermique non contrôlé :
contrôle 44 moyen / 74 max ; tête de draft 8 bits 70 / 87 ; tête + profondeur par round 74 / 89 ;
tête + fans « max » 79 / 96. Puis, une heure plus tard, **la même configuration : 8-27**. Le
facteur commun n'était pas le bouton mais l'état de la machine (`gpu_freq_mhz = 338`, le plancher
d'horloge, et `powermetrics --samplers thermal` répondant `pressure level: Trapping`).

Passe 4, machine ramenée à 34 °C avant de charger, contrôleur de ventilation installé et vérifié
(3 640 tr/min lus pendant les bras), température **et horloge GPU** enregistrées à chaque run :

| Configuration | Fans | 128 tokens | 512 tokens (même prompt) | 16k → 512 tokens | horloge GPU lue |
|---|---|---|---|---|---|
| Contrôle (tête de draft éteinte) | default | 53,9 / 49,5 / 56,6 | 34,5 / 34,6 | 31,1 | 362-786 MHz |
| Tête de draft 8 bits (item 13) | default | 53,7 / 49,5 / 49,0 | 33,4 / 35,1 | 31,3 | 426-766 MHz |
| Tête 8 bits | max (3 640 tr/min) | 57,4 / 56,5 / 55,3 | 34,5 / 36,1 | 31,7 | 493-792 MHz |
| Tête 8 bits + profondeur par round | max (3 640 tr/min) | 54,7 / 51,8 / 48,9 | 34,6 / 36,8 | 32,0 | 504-793 MHz |

**Lecture sobre de la passe 4.** Tête de draft et profondeur par round ne gagnent rien
d'appairable : les écarts tiennent dans la dispersion des runs. La ventilation fait fonctionner la
machine (die à 28-33 °C au lieu de 46-48) et stabilise le débit ; elle ne l'élève pas. Le plafond
mesuré dans cette configuration est **~55 tok/s** sur réponse courte, ~35 sur 512 tokens, ~31 depuis
un prompt de 16 000 tokens — loin des 123-129 tok/s du M5 Max : **l'objectif de 80 tok/s n'est pas
atteint par les boutons.**

**Où est la bride, mesuré.** L'horloge GPU lue pendant un décodage soutenu reste entre 400 et
800 MHz pour 13-15 W de puissance GPU sur une part de 60 cœurs. Le décodage de l'Ultra n'est donc
borné ni par la bande passante (819 GB/s), ni par la chaleur (28 °C), ni par l'acceptation des
drafts (75-84 acceptés sur 135-160, identique bras par bras) : il est borné par **le travail qu'on
donne au GPU**. C'est la nature exacte des items 4 à 7 — 31 008 declines
`fallback.nax_profile.no_matrix_units` sur un seul bras, les produits et experts de prompt non
fusionnés, le read hyper-connection refusé par classe. Tant que ces lanes ne sont pas écrites pour
la génération 15, chaque pas reste une suite de lances MLX séparées, et l'Ultra n'est pas borné par
ce qu'il a de meilleur.

**Retour en arrière assumé.** Le commit 895e95af de cette branche rendait la tête de draft quantifiée
active par défaut à partir de 96 GiB, « parce que la place est là ». Il est annulé (e78fcf51), et
`tests/test_inkling_draft_head_stays_opt_in.py` empêche que ça revienne : **la RAM d'une machine
n'est pas une receipt**, et la preuve qui avait servi (44 → 70 tok/s) était une différence d'état
thermique, pas une différence de configuration.

**Ce que la mesure exige désormais** : ouvrir une fenêtre, ramener le die sous ~40 °C avant de
charger, enregistrer température et horloge GPU à chaque run, et comparer des bras **appairés** —
une configuration mesurée deux fois dans la même fenêtre, pas une table lue une fois. Les passes 2
et 3 ont mesuré 96 puis 8 tok/s la même configuration à une heure d'écart : ce n'était pas du bruit
de moteur, c'était une dérive de machine. Prochaine question à trancher par mesure appairée : la
bride est-elle le profil choisi (`sustained`, long-context-safe, par défaut de `mtplx serve`) ou
l'absence de lanes fusionnées gen 15 — dans l'ordre, les deux.

### 5.8 Pourquoi l'horloge GPU reste basse (mesuré pendant le décodage)

`scripts/inkling_m3_ultra_gpu_clock_probe.py` échantillonne `macmon` à 100 ms **pendant** la requête,
sur la fenêtre client exacte, et rend compte du tiers initial / médian / final.

| État | Horloge GPU | actif | utilisé (`scaled`) | W GPU | tok/s |
|---|---|---|---|---|---|
| Serveur éveillé, rien à faire | 764-771 MHz | 0,03 | 0,02 | 0,0 | — |
| Réponse 128 tokens, prompt 4k chaud | 796-1380 (moy 1 201 ; dernier tiers 1 377) | 0,95 | 0,82 | 26-38 | **81,4** |
| Réponse 1 024 tokens | moy 735 ; 436 puis 480 sur les deux derniers tiers | 0,94-1,00 | 0,90 → 0,30-0,35 | 35 → 7-8 | 43,2 |
| Réponse 4 096 tokens | ~485 MHz sur toute la durée | 0,98-1,00 | 0,40 → 0,35 | ~9 | 32,0 |

Le die ne dépasse jamais 30 °C (ventilation vérifiée à ~3 640 tr/min) et la puissance GPU reste sous
40 W : **ce n'est ni thermique ni électrique**, et la part sait monter à 1 380 MHz (connue de
`macmon`). Le GPU n'est jamais inactif non plus : `gpu_active_ratio` tient à ≈ 1,0. Ce qui s'effondre
quand la réponse grandit, c'est `gpu_scaled_ratio` (0,90 → 0,35) — la fraction du GPU qu'une lance
occupe. Un gouverneur d'horloge à qui l'on donne un travail étroit et sérialisé n'a aucune raison de
monter : 485 MHz et 35 % d'utilisation sont deux lectures du même fait.

Corollaire de méthode, et correction de la passe 4 : une lecture d'horloge prise après la fin d'une
requête renvoie le repos du régulateur (764 MHz, 338 MHz en repos profond). C'est ce que le ladder
rapportait en disant « 400-800 MHz ».

### 5.9 Ce que ça implique pour les 80 tok/s

Ils existent déjà sur cette machine dans le régime chaud-court : **81,4 tok/s mesurés**, horloge au
plafond (1 377 MHz sur le dernier tiers), GPU 95 % actif et 82 % utilisé. Ce qui les fait tomber à
43 puis 32 quand la réponse s'allonge, c'est la largeur du travail par lance — donc les items 4 à 7
(lanes fusionnées gen 15) et les largeurs de prefill/verify (items 5 et 8 : 2 048 → 4 096 lignes).
Le prochain bras à écrire est celui qui prouve qu'une lance fusionnée fait remonter
`gpu_scaled_ratio` : le probe d'horloge en est le juge, maintenant qu'il mesure pendant le travail
et non après.

### 5.10 Item 4, premier pas : l'interrupteur du candidat gen 15, pas le kernel

`fast/nax_profile.py` garde sa porte fermée sur l'Ultra (`fallback.nax_profile.no_matrix_units`,
**31 008 déclins comptés** dans le bras mesuré `reference` / pack `optimized-speed` / largeur 16k, receipt
`ultra-run1/inkling-m3ultra-reference-ref-optimized-speed-16k-2026-11-28T210027Z`). Ce qui est ajouté
est la place où une candidate gen 15 peut être proposée et jugée, pas la candidate elle-même :

- `MTPLX_INKLING_NAX_PROFILE_CANDIDATE=simd` : un Mac sans unités tensorielles peut être invité à
  tenter la autre forme de la bibliothèque. Sans demande, rien ne change — même porte, même compteur,
  mêmes bits.
- Un verdict est désormais indexé par **(lignes, K, colonnes, dtype de la base, forme)** : une preuve
  pour la forme à unités tensorielles ne répond pas de la forme simdgroup, et inversement.
- Le kernel d'une candidate est **mis en cache par son texte source**. Un cache par nom seul garde le
  premier kernel construit pour tout le processus : la candidate suivante, ou le bras suivant, serait
  servi par un launch jamais jugé sur sa propre question. (C'est un défaut trouvé par un test, pas une
  précaution inventée.)
- `_SOURCE_SIMD` est `None` : la porte refuse **par nom** (`fallback.nax_profile.no_candidate_source`)
  plutôt que de lancer une supposition.

Pourquoi le kernel n'est pas écrit. Deux formes ont été tentées sur ce poste M5, et elles ont appris
ceci (écrit dans le module, à l'endroit où la source ira) :

1. `metal::simdgroup_matrix<T, rows, cols>` n'est pas l'API Metal habituelle dans un kernel MLX :
   `utils.h` de MLX met sa propre `simdgroup_matrix` dans l'espace `metal::` et son `static_assert`
   n'admet que **8x8** — d'où l'assertion de `steel::BaseMMAFrag`, « Only 8 x 8 fragment matrices are
   currently supported ». Un carreau 32x32 y est un tableau 4x4 de fragments 8x8 ; une matrice
   d'opérande 32x16 n'existe pas.
2. Ce tableau est `steel::MMATile`, et `BlockMMA` (steel/gemm/mma.h) en est l'usage par la
   bibliothèque — c'est la forme à copier : fragments dans le **type accumulateur** (float32) avec les
   bfloat16 fondus au chargement ; `for kk in 0..BK pas de 8` sur K ; `tile_matmad(Ctile, Atile,
   BTile, Ctile)` accumulé en place, N en serpentin ; opérandes acheminées par mémoire threadgroup
   via `BlockLoader` ; et le pointeur de chaque simdgroup porte déjà la coordonnée de son fil,
   `BaseMMAFrag::get_coord(thread_index_in_simdgroup)` — chaque fil tient 2 éléments d'un fragment 8x8
   à fm = (qid&4) + ((fil/2)%4), fn = (qid&2)*2 + (fil%2)*2, qid = fil/4. Les décalages de fragments
   sont (i*8)*w_x lignes par (j*8)*w_y colonnes avec w_x, w_y l'agencement des simdgroups (WM, WN),
   pas 1 et 1 ; et les bornes que `load_safe` vérifie sont des décalages de fragment, pas la ligne du
   fil.

Écrire une candidate qui ne reproduit pas cette forme ne teste pas la question du plan (« la forme de
la bibliothèque, lancée par nous sans son dispatch, bat-elle son launch sur cette part ? ») mais une
autre (« une arithmétique à nous tombe-elle d'accord avec la sienne ? ») — et sur une machine qui ne
peut pas juger, le résultat est un `refused` qui décrit notre bug, pas le matériel. Les compteurs de
mesure ne valent pas la peine d'être pollués par ça. La candidate sera écrite en copiant `BlockMMA`,
jugée bit à bit sur l'Ultra, puis jugée en tok/s et en `gpu_scaled_ratio` par le probe (§5.8).

`tests/test_inkling_fast_nax_profile_gen15.py` tient la discipline : un Mac non invité ne voit rien
changer ; un Mac invité est refusé par nom et servi par les bits de la bibliothèque ; une candidate qui
ne se prouve pas est déclinée, jamais approximée ; une part à unités tensorielles garde son launch
prouvé ; et deux candidates sont deux launches.

Et la porte est vérifiée sur la part elle-même (`scripts/inkling_m3_ultra_gate_probe.py`, receipt
`studio01:~/llm/receipts/m3-ultra/gate/g15d-gate-2026-11-29T102741Z.json`, source de la lane
`~/work/mtplx-m3ultra`, python du venv de production 2.13.3 / MLX 0.32.2, aucun serveur touché) :
`applegpu_g15d`, génération 15, « Ultra-class, no tensor units, 819 GB/s published » ; sans demande
`no_matrix_units` compté, bits de la bibliothèque servis, rien jugé ; avec `simd` demandé,
`no_candidate_source` compté, bits de la bibliothèque servis, rien jugé — donc pas de `refused:` qui
ressemblerait à un verdict sur les bits alors qu'aucun launch n'a eu lieu. Le même receipt note
`max_buffer_length` 62 620 631 040 octets et `max_recommended_working_set_size` 83 494 174 720 octets
(77,76 GiB), qui intéressent les items 12 et 13 plus tard.

**Note d'environnement, à régler et non à contourner.** Sur ce poste (CPython 3.11.15, build uv), la
suite complète segfault dans `tests/test_kv_attention_trace_526.py::test_an_abandoned_trace_does_not_
leave_later_calls_labelled_as_traces` — **avec ou sans** les changements de cette branche, vérifié en
remisant les trois fichiers. Seul, ce test échoue proprement (`SystemError: unknown opcode`, stderr
`XXX lineno: 2, opcode: 149`) au moment où `VllmMetalPagedKVCache(...)` est construit ; dans la suite
complète il tue le processus, avec une frame dans `mtplx/cache_state.py:1122 capacity` ou
`mtplx/attention_context.py:217 compiled_dispatch`. Le test provoque délibérément l'échec d'un corps
d'étape compilé (`np.asarray` sur un tableau mlx dans un corps tracé) et vérifie que le dispatcheur
s'en relève ; c'est ce chemin (corps tracé interrompu par un `ValueError` de numpy) qui ne se relève
pas sur ce palle d'interpréteur. À creuser comme item propre, pas à esquiver.

Sans rapport mais voisin : `mtplx/_engine.cpython-311-darwin.so` dans l'arbre de travail ne se charge
pas ici (`Library not loaded: @rpath/libmlx.dylib`, cherche `MTPLX/mlx/lib/`, un arrangement de build
sur source qui n'existe plus) — l'artefact date du 28 nov., il est hors git, et il est à reconstruire
contre le mlx du venv plutôt qu'à laisser traîner : un engine qui n'existe pas et un engine qui
existaient ne sont pas la même chose à mesurer.

### 5.11 La candidate gen 15 est écrite, et les six tiles de la bibliothèque sont prouvés sur l'Ultra

§5.10 est dépassé sur un point : `_SOURCE_SIMD` a une source. C'est une copie de la forme de la
bibliothèque, lue dans le paquet installé (`library_gemm.library("simd_form")` : `GEMMKernel` et sa
boucle d'étapes à mémoire threadgroup, `BlockLoader` qui décide quel simdgroup achemine quelle tranche
des opérandes, `BlockMMA` et ses fragments 8x8 en float32, K par pas de 8, N en serpentin, un seul
arrondi en bfloat16 au magasin). Ce qui n'est pas copié est le **choix** des carreaux par la
bibliothèque : `BM, BN, BK, WM, WN` arrivent comme arguments de gabarit, et la candidate n'a droit
qu'aux carreaux que la bibliothèque elle-même utilise pour ce produit — les six que `mlx.metallib`
nomme en bfloat16 `nn` (`nax_profile.SIMD_TILES`) : (32,32,16,2,2), (32,64,16,1,2), (64,32,32,2,2),
(64,32,8,4,1), (64,64,16,1,2), (64,64,16,2,2). Demander un autre carreau est refusé par nom
(`fallback.nax_profile.bad_simd_tile`), compté, et le produit de la bibliothèque sert.

Deux boutons : `MTPLX_INKLING_NAX_PROFILE_CANDIDATE=simd` et
`MTPLX_INKLING_NAX_PROFILE_SIMD_TILE=BM,BN,BK,WM,WN`. Le verdict est indexé par (lignes, K, colonnes,
dtype de la base, forme, carreau) : une preuve ne répond pas des autres largeurs ni des autres carreaux.

**Prouvé sur la part** (`scripts/inkling_m3_ultra_gate_probe.py`, receipts
`studio01:~/llm/receipts/m3-ultra/gate/final-tiles/gate2_*.json` du 29 nov., source de la lane
`~/work/mtplx-m3ultra`, python 2.13.3 / MLX 0.32.2, `applegpu_g15d`, serveur jamais touché) : **les six
carreaux sont prouvés bit à bit**, sur les deux formes du panneau — 24 lignes (un pas de décodage) et
49 152 lignes (une invite de 2 048 lignes × 24 têtes) — sans aucun compteur `fallback.*` et avec les
bits du produit de la bibliothèque servis. La candidate n'est donc pas une arithmétique approchante :
sur cette part, c'est le même produit, au bit près.

**Ce que ça ne dit pas encore.** Le même probe mesure le coût par appel dans le même processus, à
côté d'un serveur au repos et sans fenêtre thermique : 0,335 à 0,369 ms pour nous contre 0,352 à
0,387 ms pour la bibliothèque à 49 152 lignes, 0,19 à 0,22 ms à 24 lignes. **Pas de gain par appel.**
Ce qui change, c'est le nombre de lances : notre launch envoie une lance, et le produit de la
bibliothèque envoie sa conversion (`basis.astype`) puis son gemm — plus sa réduction quand il découpe
en K. La base est convertie une fois par couche et gardée (`_bf16_basis`, 16×1 024 bfloat16, plafond
de 64 entrées), ce qui retire une lance par appel du circuit de décodage §5.7 mesuré comme limité par
les lances. Est-ce que ça remonte `gpu_scaled_ratio` et les tok/s servis ? C'est la seule question qui
reste sur cet item, et c'est une fenêtre de mesure qui y répond, pas ce probe.

**Deux pièges relevés, à ne pas refaire.** `mx.fast.metal_kernel` compte sa grille en **fils**, pas en groupes de fils : une grille (1,1,1) avec un groupement de 128 ne
lance qu'un fil, et la candidate
sortait des zéros ; il faut `(carreaux_x × fils_par_groupement, carreaux_y, 1)`. Et un gabarit de
méthode membre sur un type dépendant s'écrit `kernel_t::template gemm_loop<...>` — sans `template`,
le compilateur lit `<` comme une comparaison et dit « reference to overloaded function could not be
resolved ».

**Vu sur le M5, pour ce que ça vaut** : le même launch, face au produit NAX de la bibliothèque sur
50 331 648 valeurs, diffère sur **313** d'entre elles (0,001 %, max 0,031) — du dernier bit
d'accumulation, l'ordre en K étant le seul écart possible ; et sur des panneaux étroits, MLX sur le M5
utilise déjà sa forme simdgroup, où la candidate est prouvée bit à bit. Les six carreaux donnent des
bits identiques entre eux : l'ordre en K est par pas de 8 ascendant quel que soit BM/BN/BK.

`tests/test_inkling_fast_nax_profile_gen15.py` tient la discipline : la candidate donne le produit sur
chaque carreau et chaque forme du panneau (comparé à un produit float32, à l'arrondi près) ; les
carreaux sont ceux installés et un autre est refusé par nom ; une base est convertie une fois, par la
conversion de la bibliothèque, bit à bit ; le verdict est rendu une fois par forme et carreau et un
candidat décliné rend les bits de la bibliothèque, jamais une approximation de soi ; une part à unités
tensorielles garde son launch prouvé quel que soit ce qu'on demande ; et un refus de porte ne construit
aucun kernel.

### 5.12 Item 4, jugé en service : la lance est qualifiée, elle ne donne pas les 80 tok/s

Fenêtre appariée sur studio01 le 29 nov. (production remise en place et vérifiée `ok: true` après,
pid 33069 ; lane `~/work/mtplx-m3ultra` à `ca71ffc1` ; pack forge-local `Optimized-Speed` ;
`--fan-mode max` sur les trois bras, ventilateurs lus à 3 624-3 647 RPM, die GPU 28,1-32,7 °C ;
receipts `studio01:~/llm/receipts/m3-ultra/candidate-ab/ab-all.json` et
`~/.mtplx/logs/request-log-18931.jsonl`, 21 requêtes) : trois bras, même config, le contrôle mesuré
deux fois, avant et après.

| bras | 4k × 128 tokens | 4k × 512 tokens | `fallback.nax_profile.*` dans la requête |
|---|---|---|---|
| `ab1` produit de la bibliothèque | 47,6 / 61,8 / 47,6 → **52,3** | 38,6 / 36,1 → **37,3** | présent sur chaque requête (36 295 déclins) |
| `ab2` notre launch, carreau (64,64,16,2,2) | 49,8 / 69,4 / 53,5 → **57,6** | 35,4 / 37,3 → **36,4** | **absent de toutes les requêtes** |
| `ab3` produit de la bibliothèque, encore | 60,7 / 50,7 / 51,4 → **54,3** | 35,5 / 38,3 → **36,9** | présent (39 127 déclins) |

Deux choses sont établies, et elles sont distinctes.

**Qualifiée.** Dans le service, sur les largeurs réelles (panneaux de décodage à 24 lignes et panneaux
de prefill/verify à des milliers de lignes, `engine.native.w7`/`w8` dans les mêmes requêtes), la porte a
pris notre launch à chaque profil : zéro `fallback.nax_profile.*` sur les 7 requêtes du bras `ab2`, et
le compteur revient dès le contrôle suivant. La preuve ne tenait pas seulement dans un processus de
probe ; elle tient dans le serveur.

**Pas plus vite.** 52,3 → 57,6 → 54,3 : le bras candidat est encadré par ses deux contrôles, et 37,3 →
36,4 → 36,9 ne se distingue pas. Les horloges ne remontent pas non plus (561/792/440 MHz pour `ab1`,
605/792/676 pour `ab2`, 757/660/669 pour `ab3`), et le taux d'acceptation est le même d'un bout à
l'autre (239/443, 233/473, 239/458) : même travail décodé. Supprimer ~36 000 lances de la bibliothèque
sur une session ne déplaque donc pas le signal mesuré §5.8 — un `gpu_scaled_ratio` qui tombe à 0,35 sur
réponse longue n'est pas une dette de *nombre* de lances à ces largeurs.

La candidate reste **opt-in** : elle a gagné d'être prouvée et prise, pas d'être plus rapide, et rien de
cet item ne va en service par défaut (`test_an_unasked_generation_15_mac_sees_nothing_new` tient cette
porte). Ce que l'item 4 a payé, c'est une forme qui donne les bits de la bibliothèque sur cette part et
un compteur qui le montre ; où chercher les 80 tok/s s'en trouve déplacé : non pas fusionner le produit
de profil (fait, sans effet), mais élargir le travail par lance — items 5 à 7 (round fusionné, attention
de prompt one-launch, commit) et les largeurs de prefill/verify (8, 9, 11).

**Lacune de receipt relevée au passage.** Les noms `proved:nax_profile_...` / `refused:nax_profile_...`
ne survivent pas dans `/health` ni dans la receipt de requête : `inkling_fast.process` est réinitialisé
par requête et la preuve n'est comptée qu'une fois par processus. Le compte rendu servi des déclins est
visible, la preuve une-fois-nommée ne l'est pas — à régler avec l'étiquetage `/health` déjà signalé §5.6, avant qu'un receipt publié s'appuie sur cette
table pour affirmer une preuve.
