# Evaluación de Recuperación Semántica & RAG (FAISS · Sparse vs Dense vs Híbrido)

- **Backend índice:** `faiss` (nivel RAG 4–5: recuperación densa + re-ranking híbrido + explicación fundamentada)
- **Películas indexadas:** `10158` (dimensión `448`)
## Comparativa Sparse vs. Dense vs. Híbrido (Clases 03 y 06)

| Estrategia | Coherencia de género@10 | Latencia media (ms) |
|---|---:|---:|
| Sparse (TF-IDF léxico) | `1.0000` | `121.14` |
| Dense (FAISS + Sentence-Transformers + Genome) | `0.9800` | `1936.83` |
| Híbrido (FAISS + Re-ranking calidad train) | `0.9800` | `19.67` |


## Consulta: *"dark psychological sci-fi thriller with plot twists"* — Sparse `1.00` | Dense `1.00` | Híbrido `0.90`
- **Dark Places (2015)** (Drama, Mystery, Thriller) Similitud semántica con tu consulta *'dark psychological sci-fi thriller with plot twists'*: `0.527`. Temas clave (genome): murder, based on a book, based on book, murder mystery, investigation.
- **Psycho (1960)** (Crime, Horror) Similitud semántica con tu consulta *'dark psychological sci-fi thriller with plot twists'*: `0.517`. Temas clave (genome): unusual plot structure, hitchcock, suspenseful, imdb top 250, masterpiece.
- **Nightcrawler (2014)** (Crime, Drama, Thriller) Similitud semántica con tu consulta *'dark psychological sci-fi thriller with plot twists'*: `0.512`. Temas clave (genome): crime, social commentary, tense, character study, dark.
- **Dark City (1998)** (Adventure, Film-Noir, Sci-Fi, Thriller) Similitud semántica con tu consulta *'dark psychological sci-fi thriller with plot twists'*: `0.533`. Temas clave (genome): dark fantasy, visually stunning, sci-fi, scifi, visually appealing.
- **The Loft (2014)** (Thriller) Similitud semántica con tu consulta *'dark psychological sci-fi thriller with plot twists'*: `0.525`. Temas clave (genome): twists & turns, murder mystery, thriller, suspense, twist ending.

## Consulta: *"heartwarming animated family comedy adventure"* — Sparse `1.00` | Dense `1.00` | Híbrido `1.00`
- **Family Thing, A (1996)** (Comedy, Drama) Similitud semántica con tu consulta *'heartwarming animated family comedy adventure'*: `0.481`. Temas clave (genome): adoption, segregation, race issues, culture clash, race.
- **Family Guy Presents: Blue Harvest (2007)** (Animation, Comedy) Similitud semántica con tu consulta *'heartwarming animated family comedy adventure'*: `0.474`. Temas clave (genome): parody, spoof, star wars, hilarious, funny.
- **Meet the Parents (2000)** (Comedy) Similitud semántica con tu consulta *'heartwarming animated family comedy adventure'*: `0.507`. Temas clave (genome): comedy, hilarious, very funny, funniest movies, funny.
- **Monsters, Inc. (2001)** (Adventure, Animation, Children, Comedy, Fantasy) Similitud semántica con tu consulta *'heartwarming animated family comedy adventure'*: `0.453`. Temas clave (genome): pixar animation, oscar (best animated feature), computer animation, children, monsters.
- **Croods, The (2013)** (Adventure, Animation, Comedy) Similitud semántica con tu consulta *'heartwarming animated family comedy adventure'*: `0.464`. Temas clave (genome): animation, animals, family, animated, computer animation.

## Consulta: *"classic crime mafia drama with high acclaim"* — Sparse `1.00` | Dense `0.90` | Híbrido `1.00`
- **Goodfellas (1990)** (Crime, Drama) Similitud semántica con tu consulta *'classic crime mafia drama with high acclaim'*: `0.532`. Temas clave (genome): organized crime, mafia, oscar (best supporting actor), gangster, mob.
- **Godfather, The (1972)** (Crime, Drama) Similitud semántica con tu consulta *'classic crime mafia drama with high acclaim'*: `0.515`. Temas clave (genome): francis ford copolla, organized crime, masterpiece, oscar (best directing), mafia.
- **Godfather: Part II, The (1974)** (Crime, Drama) Similitud semántica con tu consulta *'classic crime mafia drama with high acclaim'*: `0.492`. Temas clave (genome): francis ford copolla, oscar (best directing), oscar (best supporting actor), organized crime, oscar (best picture).
- **American Gangster (2007)** (Crime, Drama, Thriller) Similitud semántica con tu consulta *'classic crime mafia drama with high acclaim'*: `0.529`. Temas clave (genome): organized crime, gangster, gangsters, crime, mafia.
- **Perfect Crime, The (Crimen Ferpecto) (Ferpect Crime) (2004)** (Comedy, Crime, Thriller) Similitud semántica con tu consulta *'classic crime mafia drama with high acclaim'*: `0.512`. Temas clave (genome): spanish, dark humor, obsession, comedy, narrated.

## Consulta: *"supernatural horror ghost haunted house"* — Sparse `1.00` | Dense `1.00` | Híbrido `1.00`
- **House on Haunted Hill (1959)** (Drama, Horror, Thriller) Similitud semántica con tu consulta *'supernatural horror ghost haunted house'*: `0.571`. Temas clave (genome): haunted house, ghosts, horror, supernatural, creepy.
- **House (Hausu) (1977)** (Comedy, Fantasy, Horror) Similitud semántica con tu consulta *'supernatural horror ghost haunted house'*: `0.501`. Temas clave (genome): weird, criterion, surreal, bizarre, haunted house.
- **House (1986)** (Comedy, Fantasy, Horror) Similitud semántica con tu consulta *'supernatural horror ghost haunted house'*: `0.600`. Temas clave (genome): haunted house, horror, ghosts, supernatural, demons.
- **Haunting, The (1963)** (Horror, Thriller) Similitud semántica con tu consulta *'supernatural horror ghost haunted house'*: `0.498`. Temas clave (genome): haunted house, supernatural, ghosts, horror, scary.
- **Haunted (1995)** (Drama, Thriller) Similitud semántica con tu consulta *'supernatural horror ghost haunted house'*: `0.554`. Temas clave (genome): supernatural, ghosts, haunted house, creepy, suspense.

## Consulta: *"romantic period drama in historical setting"* — Sparse `1.00` | Dense `1.00` | Híbrido `1.00`
- **Jeanne Dielman, 23 Quai du Commerce, 1080 Bruxelles (1975)** (Drama) Similitud semántica con tu consulta *'romantic period drama in historical setting'*: `0.480`. Temas clave (genome): criterion, loneliness, long, masterpiece, obsession.
- **Scenes From a Marriage (Scener ur ett äktenskap) (1973)** (Drama) Similitud semántica con tu consulta *'romantic period drama in historical setting'*: `0.541`. Temas clave (genome): intimate, relationships, marriage, loneliness, divorce.
- **Servant, The (1963)** (Drama) Similitud semántica con tu consulta *'romantic period drama in historical setting'*: `0.495`. Temas clave (genome): manipulation, enigmatic, reflective, england, criterion.
- **Talk of the Town, The (1942)** (Comedy, Romance, Thriller) Similitud semántica con tu consulta *'romantic period drama in historical setting'*: `0.465`. Temas clave (genome): screwball comedy, murder, comedy, drama, suspense.
- **North & South (2004)** (Drama, Romance) Similitud semántica con tu consulta *'romantic period drama in historical setting'*: `0.458`. Temas clave (genome): literary adaptation, love story, costume drama, romantic, 18th century.
