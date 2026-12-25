# Kite Quay Mutual | 2032 home mortgage payment sheet

**ARC-17 Monthly instalment.** Repay principal P in n equal monthly instalments, n = 12 times the requested years. Convert the quoted annual percentage to r by dividing by 1200. Monthly payment = P * r / (1 - (1 + r)^(-n)). Round each quoted payment to whole dollars, halves upward, before using it in a ratio.

**ARC-33 Servicing capacity.** Debt servicing ratio (DSR) = (monthly payment + total existing monthly loan repayments) / recognised monthly income. The inclusive ceiling is 46%. Count instalments still due, never outstanding principal or settled loans.

**ARC-59 Adverse fixing.** Stress test the original principal over the requested term at the annual mortgage rate plus 2.45 percentage points. Replace only the payment in the DSR formula. Stress DSR must be no greater than 55%.

Compare unrounded ratios. If recognised income is zero, both debt ratios are undefined and both tests fail.
