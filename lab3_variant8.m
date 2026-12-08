%% DSP Laboratory Work No 3 - z-Transform, Inverse z-Transform, Pole-Zero Plots
% Variant 8
% Task 1: a = -0.7, b = 0.25, A = 2, B = -2
% Task 2: p1 = 2, p2 = 0.5, c0 = 1, c1 = 0.5, ROC: anti-causal
% Task 3-4: r = 0.86, theta = 80 deg, phi = 150 deg
if exist('OCTAVE_VERSION', 'builtin'), pkg load signal symbolic; warning('off', 'all'); end
clear; clc; close all; format long g

%% ===================== Task 1 - forward z-transform =====================
fprintf('===== TASK 1 =====\n');
a = -0.7; b = 0.25; A = 2; B = -2;
syms n z
as = sym(-7)/10; bs = sym(1)/4;      % exact a, b for the symbolic engine
X = simplify(ztrans(A*as^n + B*bs^n, n, z)) % symbolic z-transform
num = [A+B, -(A*b+B*a)];            % formula (2), numerator in z^-1
den = [1, -(a+b), a*b];          % formula (2), denominator in z^-1
fprintf('num = [%g %g], den = [%g %g %g]\n', num, den);
Xhand = (num(1) + num(2)*z^-1) / (den(1) + den(2)*z^-1 + den(3)*z^-2);
zt = [2, 1.5, -3, 0.8+0.5i];      % test points inside ROC |z| > 0.7
err_sym = max(abs(double(subs(X, z, zt)) - double(subs(Xhand, z, zt))));
fprintf('max |X_ztrans - X_hand| at test points in ROC = %.3e\n', err_sym);
fprintf('poles of X(z): '); fprintf('%g ', roots(den)); fprintf('-> ROC |z| > %g\n', max(abs(roots(den))));
N = 20; nn = 0:N-1;
x_true = A*a.^nn + B*b.^nn;
x_ps = filter(num, den, [1 zeros(1,N-1)]); % power series of X(z)
fprintf(' n x_true[n]          x_ps[n]\n');
fprintf('%3d %14.10f %14.10f\n', [nn(1:8); x_true(1:8); x_ps(1:8)]);
fprintf('max |x_true - x_ps| over 20 samples = %.3e\n', max(abs(x_true - x_ps)));
figure('visible','off');
stem(nn, x_true, 'filled'); hold on; plot(nn, x_ps, 'rx', 'MarkerSize', 9, 'LineWidth', 1.5);
xlabel('n'); ylabel('x[n]'); grid on;
legend('x[n] = 2(-0.7)^n - 2(0.25)^n', 'power series (filter)');
title('Task 1: x[n] and power series of X(z)');
print('-dpng', '-r150', 'fig1_task1.png');

%% ===================== Task 2 - inverse z-transform =====================
fprintf('\n===== TASK 2 =====\n');
p1 = 2; p2 = 0.5; c0 = 1; c1 = 0.5;
bX = [c0 c1]; aX = conv([1 -p1], [1 -p2]);
fprintf('aX = [%g %g %g]\n', aX);
R1_hand = (c0*p1 + c1)/(p1 - p2); % formula (3)
R2_hand = (c0*p2 + c1)/(p2 - p1);
fprintf('By hand: R1 = %.6f, R2 = %.6f\n', R1_hand, R2_hand);
[R, p, k] = residuez(bX, aX)        % residues, poles, direct term
n = -5:5;
% anti-causal ROC |z| < 0.5: both poles lie outside the ROC -> both terms anti-causal
x_anti = -(R(1)*p(1).^n + R(2)*p(2).^n) .* (n <= -1);
fprintf(' n x_anti[n]\n'); fprintf('%3d %12.4f\n', [n; x_anti]);
% check: the series sum x[n] z^-n must converge to X(z) at a point inside |z| < 0.5
z0 = 0.4*exp(1i*0.4); nl = -400:400;
xl = -(R(1)*p(1).^nl + R(2)*p(2).^nl) .* (nl <= -1);
Xsum = sum(xl .* z0.^(-nl));
Xdir = polyval(fliplr(bX), 1/z0) / polyval(fliplr(aX), 1/z0);
fprintf('check at z0 = 0.4e^{j0.4}: |sum x[n]z0^-n - X(z0)| = %.3e\n', abs(Xsum - Xdir));
figure('visible','off');
stem(n, x_anti, 'filled'); xlabel('n'); ylabel('x[n]'); grid on;
title('Task 2: anti-causal inverse, |z| < 0.5');
print('-dpng', '-r150', 'fig2_task2.png');

%% ============ Task 3 - pole-zero plot and frequency response ============
fprintf('\n===== TASK 3 =====\n');
r = 0.86; theta = 80*pi/180; phi = 150*pi/180;
b = [1 -2*cos(phi) 1]; a = [1 -2*r*cos(theta) r^2];
fprintf('b = [%.4f %.4f %.4f], a = [%.4f %.4f %.4f]\n', b, a);
zeros_ = roots(b), poles = roots(a), abs_poles = abs(poles)
if all(abs(poles) < 1), disp('All poles inside unit circle -> causal system is STABLE');
else, disp('Pole(s) outside unit circle -> causal system is UNSTABLE'); end
figure('visible','off'); zplane(b, a); title('Pole-zero plot (r = 0.86, \theta = 80 deg, \phi = 150 deg)');
print('-dpng', '-r150', 'fig3_zplane.png');
[H, w] = freqz(b, a, 4096);
[Hmax, kmax] = max(abs(H));
fprintf('peak at w = %.4f rad (%.2f deg), |H| = %.3f (%.2f dB)\n', w(kmax), w(kmax)*180/pi, Hmax, 20*log10(Hmax))
[Hmin, kmin] = min(abs(H));
fprintf('null at w = %.4f rad (%.2f deg), |H| = %.2e\n', w(kmin), w(kmin)*180/pi, Hmin)
fprintf('H(1) = %.4f, H(-1) = %.4f\n', polyval(b,1)/polyval(a,1), polyval(b,-1)/polyval(a,-1))
% (d) repeat for r = 0.98 and r = 0.6
rs = [0.6 0.86 0.98]; Hall = zeros(4096, 3);
fprintf('\n r w_peak(deg) |H|max dB                     -3dB width(deg) H(1) H(-1)\n');
for i = 1:3
  ai = [1 -2*rs(i)*cos(theta) rs(i)^2];
  [Hi, w] = freqz(b, ai, 4096); Hall(:,i) = Hi;
  [hm, km] = max(abs(Hi));
  above = find(abs(Hi) >= hm/sqrt(2));
  bw = (w(max(above)) - w(min(above)))*180/pi;
  fprintf('%5.2f %9.2f %9.3f %7.2f %10.2f                %8.4f %8.4f\n', rs(i), w(km)*180/pi, hm, ...
        20*log10(hm), bw, polyval(b,1)/polyval(ai,1), polyval(b,-1)/polyval(ai,-1));
end
figure('visible','off');
subplot(2,1,1); plot(w/pi, abs(H), 'LineWidth', 1.2); ylabel('|H|'); grid on;
title('Magnitude response, r = 0.86');
subplot(2,1,2); plot(w/pi, 20*log10(abs(H)+eps), 'LineWidth', 1.2); ylabel('dB');
xlabel('\omega/\pi'); grid on; ylim([-80 30]);
print('-dpng', '-r150', 'fig4_freqz.png');
figure('visible','off');
subplot(2,1,1); plot(w/pi, abs(Hall), 'LineWidth', 1.2); ylabel('|H|'); grid on;
legend('r = 0.6', 'r = 0.86', 'r = 0.98'); title('Effect of pole radius r');
subplot(2,1,2); plot(w/pi, 20*log10(abs(Hall)+eps), 'LineWidth', 1.2); ylabel('dB');
xlabel('\omega/\pi'); grid on; ylim([-80 40]);
print('-dpng', '-r150', 'fig5_r_compare.png');

%% ============= Task 4 - closed-form impulse response =============
fprintf('\n===== TASK 4 =====\n');
[R, p, k] = residuez(b, a)
fprintf('|R1| = %.6f, angle(R1) = %.6f rad, |p1| = %.4f, angle(p1) = %.6f rad\n', ...
     abs(R(1)), angle(R(1)), abs(p(1)), angle(p(1)));
n = 0:29;
h_cf = 2*abs(R(1))*abs(p(1)).^n .* cos(angle(p(1))*n + angle(R(1)));
h_cf(1) = h_cf(1) + k;        % direct term at n = 0
h = impz(b, a, 30).';
fprintf(' n     impz h[n]      closed form\n');
fprintf('%3d %14.8f %14.8f\n', [n(1:10); h(1:10); h_cf(1:10)]);
fprintf('max |h - h_cf| over 30 samples = %.3e\n', max(abs(h - h_cf)));
figure('visible','off');
stem(n, h, 'filled'); hold on; plot(n, h_cf, 'r.', 'MarkerSize', 16); grid on;
xlabel('n'); ylabel('h[n]'); legend('impz', 'closed form');
title('Task 4: impulse response, r = 0.86, \theta = 80 deg');
print('-dpng', '-r150', 'fig6_impulse.png');
