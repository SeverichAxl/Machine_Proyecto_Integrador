# Inspección cualitativa de embeddings semánticos

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2 (cuda)`
- **Dimensión final:** `448` (películas: `10158`)
- **Cobertura genome:** `100.0%`
- **Coherencia de género (Jaccard@5 en muestra de 500):** `0.5603`

### Shawshank Redemption, The (1994) (`Crime|Drama`)
- Forrest Gump (1994) (`Comedy|Drama|Romance|War`) — sim=0.734
- Prisoners (2013) (`Drama|Mystery|Thriller`) — sim=0.672
- Sling Blade (1996) (`Drama`) — sim=0.669
- Schindler's List (1993) (`Drama|War`) — sim=0.646
- Usual Suspects, The (1995) (`Crime|Mystery|Thriller`) — sim=0.642

### Forrest Gump (1994) (`Comedy|Drama|Romance|War`)
- Shawshank Redemption, The (1994) (`Crime|Drama`) — sim=0.734
- Schindler's List (1993) (`Drama|War`) — sim=0.671
- Braveheart (1995) (`Action|Drama|War`) — sim=0.667
- Green Mile, The (1999) (`Crime|Drama`) — sim=0.663
- Jerry Maguire (1996) (`Drama|Romance`) — sim=0.661

### Pulp Fiction (1994) (`Comedy|Crime|Drama|Thriller`)
- Jackie Brown (1997) (`Crime|Drama|Thriller`) — sim=0.669
- Sicario (2015) (`Crime|Drama|Mystery`) — sim=0.649
- True Romance (1993) (`Crime|Thriller`) — sim=0.648
- Reservoir Dogs (1992) (`Crime|Mystery|Thriller`) — sim=0.646
- Whiplash (2013) (`(no genres listed)`) — sim=0.641

### Silence of the Lambs, The (1991) (`Crime|Horror|Thriller`)
- Look of Silence, The (2014) (`Documentary`) — sim=0.685
- Shining, The (1980) (`Horror`) — sim=0.668
- Hearts of Darkness: A Filmmakers Apocalypse (1991) (`Documentary`) — sim=0.665
- Goodfellas (1990) (`Crime|Drama`) — sim=0.639
- Silence (2016) (`Drama|Thriller`) — sim=0.636

### Matrix, The (1999) (`Action|Sci-Fi|Thriller`)
- Matrix Revolutions, The (2003) (`Action|Adventure|Sci-Fi|Thriller|IMAX`) — sim=0.782
- Matrix Reloaded, The (2003) (`Action|Adventure|Sci-Fi|Thriller|IMAX`) — sim=0.765
- Dark City (1998) (`Adventure|Film-Noir|Sci-Fi|Thriller`) — sim=0.673
- Ex Machina (2015) (`Drama|Sci-Fi|Thriller`) — sim=0.669
- Equilibrium (2002) (`Action|Sci-Fi|Thriller`) — sim=0.661

### Star Wars: Episode IV - A New Hope (1977) (`Action|Adventure|Sci-Fi`)
- Star Wars: Episode VI - Return of the Jedi (1983) (`Action|Adventure|Sci-Fi`) — sim=0.864
- Star Wars: Episode V - The Empire Strikes Back (1980) (`Action|Adventure|Sci-Fi`) — sim=0.859
- Star Wars: Episode VII - The Force Awakens (2015) (`Action|Adventure|Fantasy|Sci-Fi|IMAX`) — sim=0.808
- Star Wars: Episode I - The Phantom Menace (1999) (`Action|Adventure|Sci-Fi`) — sim=0.772
- Star Wars: Episode III - Revenge of the Sith (2005) (`Action|Adventure|Sci-Fi`) — sim=0.764
