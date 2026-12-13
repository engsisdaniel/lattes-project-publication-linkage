-- Cópias de projeto de natureza PESQUISA nos currículos que têm artigos na base, com texto e equipe
COPY (
select c.lattes, ai||'.'||pi||'.'||ri pkey,
  pr->>'@ANO-INICIO' ano_ini, pr->>'@ANO-FIM' ano_fim, pr->>'@SITUACAO' situacao,
  coalesce(pr->>'@NOME-DO-PROJETO','') nome,
  coalesce(pr->>'@DESCRICAO-DO-PROJETO','') descricao,
  (select bool_or(m->>'@NRO-ID-CNPQ'=c.lattes and m->>'@FLAG-RESPONSAVEL'='SIM') from jsonb_path_query(pr,'lax $."EQUIPE-DO-PROJETO"."INTEGRANTES-DO-PROJETO"[*]') m) dono_resp,
  (select string_agg(m->>'@NRO-ID-CNPQ',' ') from jsonb_path_query(pr,'lax $."EQUIPE-DO-PROJETO"."INTEGRANTES-DO-PROJETO"[*]') m where coalesce(m->>'@NRO-ID-CNPQ','')<>'') membros_id
from curriculos_completos c
cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
where pr->>'@NATUREZA'='PESQUISA'
  and c.lattes in (select distinct lattes from artigos)
) TO STDOUT WITH CSV HEADER;
