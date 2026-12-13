-- Articles (one row per CV), original title and Lattes IDs of the coauthors
COPY (
select id, lattes, sequencia as seq, ano as pub_year, titulo as title, titulo_normalizado as title_norm, idioma as language,
  (select string_agg(a->>'lattes',' ') from jsonb_array_elements(autores) a where coalesce(a->>'lattes','')<>'') as coauthor_ids
from __ARTICLES__) TO STDOUT WITH CSV HEADER;
