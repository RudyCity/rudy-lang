#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testAiBpeMergesSuite(void) {
    printf("Running AI BPE Rank-Priority Merges & Tokenizer Parity Suite...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "\n"
        "# 1. Rank-Priority BPE Merge Ordering Test\n"
        "# Letters: c, a, t, d, o, g\n"
        "# Pairs: 'c a' (rank 0), 'ca t' (rank 1), 'd o' (rank 2), 'do g' (rank 3)\n"
        "vocab = {\n"
        "    'c': 0, 'a': 1, 't': 2, 'd': 3, 'o': 4, 'g': 5,\n"
        "    'ca': 6, 'cat': 7, 'do': 8, 'dog': 9, ' ' : 10\n"
        "}\n"
        "merges = ['c a', 'ca t', 'd o', 'do g']\n"
        "tok = torch.tokenizer.BPE(vocab, merges)\n"
        "assert tok != None, 'BPE with merges instantiated'\n"
        "assert tok.vocab_size() >= 10, 'Vocab size correct'\n"
        "\n"
        "# Check ID to token and token to ID for dictionary inputs\n"
        "assert tok.token_to_id('cat') == 7, 'token_to_id matches for dict input'\n"
        "assert tok.id_to_token(7) == 'cat', 'id_to_token matches for dict input'\n"
        "assert tok.id_to_token(9) == 'dog', 'id_to_token matches dog'\n"
        "\n"
        "# Encode using merges: 'c'+'a' -> 'ca' (rank 0), 'ca'+'t' -> 'cat' (rank 1)\n"
        "enc = tok.encode('cat dog')\n"
        "assert enc != None, 'Encoded tensor created'\n"
        "enc_list = [int(x) for x in enc.tolist()]\n"
        "# Must contain token 7 ('cat') and token 9 ('dog')\n"
        "assert 7 in enc_list, 'cat merged to single token ID 7'\n"
        "assert 9 in enc_list, 'dog merged to single token ID 9'\n"
        "\n"
        "# 2. Priority Rank Competence Test\n"
        "# Given 'abc', if 'b c' has lower rank than 'a b', 'b c' must be merged first!\n"
        "vocab2 = {'a': 0, 'b': 1, 'c': 2, 'ab': 3, 'bc': 4, 'abc': 5}\n"
        "# merges: 'b c' is rank 0 (higher priority), 'a b' is rank 1\n"
        "merges2 = ['b c', 'a b']\n"
        "tok2 = torch.tokenizer.BPE(vocab2, merges2)\n"
        "enc2 = [int(x) for x in tok2.encode('abc').tolist()]\n"
        "# 'b c' merged into 'bc' (ID 4), 'a' stays 0\n"
        "assert 4 in enc2, 'bc merged due to higher rank priority'\n"
        "\n"
        "# 3. Dictionary-based Vocab Decode Roundtrip\n"
        "d_vocab = {'hello': 0, 'Ġworld': 1, '<pad>': 2}\n"
        "tok_dict = torch.tokenizer.BPE(d_vocab, ['hello Ġworld'])\n"
        "assert tok_dict.id_to_token(0) == 'hello', 'Dict vocab correctly indexed at 0'\n"
        "assert tok_dict.id_to_token(1) == 'Ġworld', 'Dict vocab correctly indexed at 1'\n"
        "dec_text = tok_dict.decode([0, 1])\n"
        "assert 'hello' in dec_text and 'world' in dec_text, 'Decode correctly restored words'\n"
        "\n"
        "# 4. Backwards-compatibility: Empty Merges Fallback\n"
        "legacy_tok = torch.tokenizer.BPE(['hello', 'world', ' '])\n"
        "l_enc = legacy_tok.encode('hello world')\n"
        "l_dec = legacy_tok.decode(l_enc)\n"
        "assert 'hello' in l_dec and 'world' in l_dec, 'Legacy fallback works'\n"
        "\n"
        "# 5. Special Tokens Integration with Merges\n"
        "spec_vocab = {'<|im_start|>': 0, '<|im_end|>': 1, 'system': 2, 'Ġuser': 3}\n"
        "spec_tok = torch.tokenizer.BPE(spec_vocab, [], {'<|im_start|>': 0, '<|im_end|>': 1})\n"
        "s_enc = [int(x) for x in spec_tok.encode('<|im_start|>system<|im_end|>').tolist()]\n"
        "assert s_enc[0] == 0, 'Special token start encoded directly'\n"
        "assert s_enc[-1] == 1, 'Special token end encoded directly'\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testAiBpeMergesSuite execution!\n");
        exit(1);
    }

    validateObjects("testAiBpeMergesSuite");
    freeVM();
    printf("AI BPE Rank-Priority Merges Suite passed successfully.\n");
}
