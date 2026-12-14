-- Sibling copies: RESEARCH projects in the members' CVs (list in :ids) and the articles each copy declares (title).
-- One row per copy without a declared article (title null) or per declared article.
COPY (
select c.lattes, ai||'.'||pi||'.'||ri as pkey, pr->>'@ANO-INICIO' as start_year, pr->>'@ANO-FIM' as end_year, coalesce(pr->>'@NOME-DO-PROJETO','') as name,
       ct->>'@TITULO-DA-PRODUCAO-CT' as title
from __CVS__ c
cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
left join lateral (select x ct from jsonb_path_query(pr,'lax $."PRODUCOES-CT-DO-PROJETO"."PRODUCAO-CT-DO-PROJETO"[*]') x
                   where regexp_replace(x->>'@TIPO-PRODUCAO-CT','\s+',' ','g') like 'Artigo publicado em%') d on true
where pr->>'@NATUREZA'='PESQUISA' and c.lattes = any(:ids)
) TO STDOUT WITH CSV HEADER;
