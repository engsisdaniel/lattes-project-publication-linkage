-- Artigos (linha por currículo), título original e IDs Lattes dos coautores
COPY (
select id, lattes, sequencia, ano, titulo, titulo_normalizado, idioma,
  (select string_agg(a->>'lattes',' ') from jsonb_array_elements(autores) a where coalesce(a->>'lattes','')<>'') coaut_id
from artigos) TO STDOUT WITH CSV HEADER;
