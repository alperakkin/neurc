#include "normalization.h"
#include <stdlib.h>

m_double string_to_double(char *str) {
    char *endptr;
    m_double val = strtod(str, &endptr);
    return val;
  
}