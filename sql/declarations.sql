-- Declared items of article type (prefix match; ~78% with mojibake), CVs that have articles
COPY (
select c.lattes, ai||'.'||pi||'.'||ri as pkey, ct->>'@SEQUENCIA-PRODUCAO-CT' as prod_seq
from curriculos_completos c
cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
cross join lateral jsonb_path_query(pr,'lax $."PRODUCOES-CT-DO-PROJETO"."PRODUCAO-CT-DO-PROJETO"[*]') ct
where pr->>'@NATUREZA'='PESQUISA'
  and regexp_replace(ct->>'@TIPO-PRODUCAO-CT','\s+',' ','g') like 'Artigo publicado em%'
  and c.lattes in (select distinct lattes from artigos)
) TO STDOUT WITH CSV HEADER;
