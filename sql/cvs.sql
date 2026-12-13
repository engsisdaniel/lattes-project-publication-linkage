-- All CVs (the sampling unit of the D4 split). Only well-formed Lattes IDs (16 digits): the server table has a few rows
-- whose lattes column holds other text (e.g. a name with quotes), which would also break the CSV reading downstream.
COPY (select distinct lattes from __CVS__ where lattes ~ '^[0-9]{16}$') TO STDOUT WITH CSV HEADER;
