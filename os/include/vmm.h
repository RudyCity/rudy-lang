/* RudyOS v0.6 hardware-virtualization interface (KVM-PLAN H0/H2). */
#ifndef VMM_H
#define VMM_H

#include "rudyos.h"

/* H0: probe CPUID/feature-control once and print the result at boot. */
void vmm_probe(void);

/* H2: when SVM is available, run the VMMCALL round-trip guest and print the
 * intercept; otherwise print a SKIP line. */
void vmm_selftest(void);

int vmm_vmx_supported(void);
int vmm_svm_supported(void);
int vmm_nx_supported(void);

#endif
