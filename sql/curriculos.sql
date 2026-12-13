-- Todos os currículos (unidade de sorteio da divisão D4)
COPY (select lattes from curriculos_completos) TO STDOUT WITH CSV HEADER;
