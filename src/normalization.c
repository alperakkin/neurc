#include "normalization.h"
#include <stdlib.h>

m_float string_to_m_float(char *str) {
    char *endptr;
    m_float val = strtof(str, &endptr);
    return val;
  
}