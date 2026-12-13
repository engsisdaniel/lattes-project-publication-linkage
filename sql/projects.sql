-- Copies of RESEARCH projects in the CVs that have articles in the database, with text and team
COPY (
select c.lattes, ai||'.'||pi||'.'||ri as pkey,
  pr->>'@ANO-INICIO' as start_year, pr->>'@ANO-FIM' as end_year, pr->>'@SITUACAO' as status,
  coalesce(pr->>'@NOME-DO-PROJETO','') as name,
  coalesce(pr->>'@DESCRICAO-DO-PROJETO','') as description,
  (select bool_or(m->>'@NRO-ID-CNPQ'=c.lattes and m->>'@FLAG-RESPONSAVEL'='SIM') from jsonb_path_query(pr,'lax $."EQUIPE-DO-PROJETO"."INTEGRANTES-DO-PROJETO"[*]') m) as owner_is_lead,
  (select string_agg(m->>'@NRO-ID-CNPQ',' ') from jsonb_path_query(pr,'lax $."EQUIPE-DO-PROJETO"."INTEGRANTES-DO-PROJETO"[*]') m where coalesce(m->>'@NRO-ID-CNPQ','')<>'') as member_ids
from curriculos_completos c
cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
where pr->>'@NATUREZA'='PESQUISA'
  and c.lattes in (select distinct lattes from artigos)
) TO STDOUT WITH CSV HEADER;
