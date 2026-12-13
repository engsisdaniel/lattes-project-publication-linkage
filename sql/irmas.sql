-- Cópias irmãs: projetos de PESQUISA nos currículos dos membros (lista em :ids) e os artigos que cada cópia declara (título).
-- Uma linha por cópia sem declaração de artigo (titulo nulo) ou por artigo declarado.
COPY (
select c.lattes, ai||'.'||pi||'.'||ri pkey, pr->>'@ANO-INICIO' ano_ini, coalesce(pr->>'@NOME-DO-PROJETO','') nome,
       ct->>'@TITULO-DA-PRODUCAO-CT' titulo
from curriculos_completos c
cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
left join lateral (select x ct from jsonb_path_query(pr,'lax $."PRODUCOES-CT-DO-PROJETO"."PRODUCAO-CT-DO-PROJETO"[*]') x
                   where regexp_replace(x->>'@TIPO-PRODUCAO-CT','\s+',' ','g') like 'Artigo publicado em%') d on true
where pr->>'@NATUREZA'='PESQUISA' and c.lattes = any(string_to_array(:'ids', ','))
) TO STDOUT WITH CSV HEADER;
