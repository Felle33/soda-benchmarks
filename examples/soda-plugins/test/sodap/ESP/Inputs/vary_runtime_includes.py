"""Copy the runtime sources and headers of the plugin and vary how they include each other, to test header staging:
ESPRuntime.h includes DmaTransport.h with the spelling `# include  "..."`, and a chain of two new headers is added
(ESPRuntime.h -> StagedNestedA.h -> StagedNestedB.h, the first with a tab after `#`), and StagedNestedB.h
includes a sibling by its bare name and a header in a subdirectory, which includes relative to itself.
usage: vary_runtime_includes.py <examples/soda-plugins> <copy>"""
import shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for d in ('include/sodap/ExecutionEngine', 'lib/sodap/ExecutionEngine'): shutil.copytree(src/d, dst/d)
inc = dst/'include/sodap/ExecutionEngine'; h = inc/'ESPRuntime.h'; text = h.read_text()
plain = '#include "sodap/ExecutionEngine/DmaTransport.h"'
assert text.count(plain) == 1, 'ESPRuntime.h no longer includes DmaTransport.h this way; update the fixture'
h.write_text(text.replace(plain, '# include  "sodap/ExecutionEngine/DmaTransport.h"\n#\tinclude "sodap/ExecutionEngine/StagedNestedA.h"'))
(inc/'StagedNestedA.h').write_text('#pragma once\n  #  include   "sodap/ExecutionEngine/StagedNestedB.h" // nested\n')
(inc/'StagedNestedB.h').write_text('#pragma once\n#define STAGED_NESTED_B 1\n#include "StagedSibling.h"\n#include "detail/StagedBelow.h"\n')
# A sibling include (relative to the including header, as the preprocessor resolves it), a header in a
# subdirectory that includes its own sibling and one from the directory above.
(inc/'StagedSibling.h').write_text('#pragma once\n#define STAGED_SIBLING 1\n')
(inc/'detail').mkdir()
(inc/'detail/StagedBelow.h').write_text('#pragma once\n#include "StagedBeside.h"\n#include "../StagedSibling.h"\n')
(inc/'detail/StagedBeside.h').write_text('#pragma once\n#define STAGED_BESIDE 1\n')
