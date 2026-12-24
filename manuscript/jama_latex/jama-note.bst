ENTRY
  { note }
  { }
  { }

FUNCTION {begin.bib}
{ "\begin{thebibliography}{99}" write$ newline$ }

FUNCTION {end.bib}
{ newline$ "\end{thebibliography}" write$ newline$ }

FUNCTION {output.bibitem}
{ newline$
  "\bibitem{" write$
  cite$ write$
  "}" write$
  newline$
}

FUNCTION {misc}
{ output.bibitem
  note empty$
    { "[Missing approved reference text]" write$ }
    { note write$ }
  if$
  newline$
}

FUNCTION {default.type} { misc }

READ

EXECUTE {begin.bib}
ITERATE {call.type$}
EXECUTE {end.bib}
