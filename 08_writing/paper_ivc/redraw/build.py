from pathlib import Path
s=Path('original.tex').read_text(encoding='utf-8-sig')
s=s.replace('The median of 3,043 non-empty triplets is a measured value; the other counts are fixed budgets.',r'In panel b the dark origin and blue surface mark the observed depth range. The colored query point illustrates three possible depth relations.').replace(', lower tier',', panels b and c')
a=s.index('Solid lines are E06');b=s.index('\n',a)
s=s[:a]+r'Bars share a 0--100\% scale. Two E06 variants use a hard free-space test or omit match support. Translation bounds are 0.6, 1.2 and 1.8\,m respectively. No per-band intervals were computed.}'+s[b:]
a=s.index('; the $k^\\ast$ markers');b=s.index('Development and V1 pools',a)
s=s[:a]+r'. Open circles show observed proportions at median $k$ in bins with at least ten pairs. Size increases with bin count. The dashed curve uses support only. Curves below the minimum observed $k$ are extrapolations. '+s[b:]
s=s.replace('and normalized within each bin.',r'with within-bin success rates at left and failure counts at right. Darker shading indicates larger counts (0, 1--4, 5--9, 10--19, 20 or more).')
Path('main.tex').write_text(s,encoding='utf-8')
