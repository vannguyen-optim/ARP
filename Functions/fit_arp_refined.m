function [x,status,trace] = fit_arp_refined(M,x)
% Postprocess the returned ARP point on its support and orthant. This is a
% separate numerical comparison, outside the exact-ARP convergence theorem.
% Trace columns: SQP iterations, original certificate, original merit,
% excess classification slack, upper bound on the excess.
[R0,G0,gap0,bound0] = refined_certificate(M,x);
trace = [0 R0 G0 gap0 bound0];
% Use the inexpensive admissible bound during line search; recheck the
% best candidate with the same refined certificate as the input.
start = x;
bestR = evaluate(M,x);
bestG = G0;
tol = 1e-5;
status = "already_certified";
if R0 <= tol && max([0;M.A*x-M.b]) <= 1e-8
    return
end

p = M.p;
active = find(x(1:p) ~= 0);
nActive = numel(active);
d = size(M.D,2);
keep = [active;(p+1:d)'];
signs = [sign(x(active));ones(d-p,1)];
design = M.D(:,keep)*spdiags(signs,0,numel(keep),numel(keep));
u0 = signs.*x(keep);
% Keep the square-root derivative finite throughout the solve, including
% when a line search visits the lower bound. These bounds are never above
% the starting magnitudes; acceptance always uses the original problem.
floorMag = zeros(nActive,1);
if nActive>0
    floorMag = min(.5*u0(1:nActive),1e-12);
    floorMag = min(u0(1:nActive),max(realmin,floorMag));
end
lower = [floorMag;-Inf(d-p+1,1)];
meritTol = 100*eps(max(1,abs(G0)));
iterations = 0;
minimalSlack = start;
if M.spam
    minimalSlack(p+2:end) = max(0,1-M.y.*(M.D*start(1:d)));
end
consider(u0);
if bestR <= tol
    status = "minimum_slack";
    finalize();
    return
end

[h0,~] = values(u0);
opts = optimoptions('fmincon','Algorithm','sqp','Display','off',...
    'SpecifyObjectiveGradient',true,'SpecifyConstraintGradient',true,...
    'OptimalityTolerance',1e-12,'ConstraintTolerance',1e-13,...
    'StepTolerance',1e-14,'MaxIterations',500,'OutputFcn',@monitor);
try
    [z,~,flag,out] = fmincon(@objective,[u0;max(h0)],[],[],[],[],...
        lower,[],@constraints,opts);
    iterations = out.iterations;
    consider(z(1:end-1));
    status = "sqp_" + string(flag);
catch failure
    warning('ARP:RefinementSQP','SQP refinement ended early (%s): %s',...
        failure.identifier,failure.message);
    status = "sqp_error_" + string(failure.identifier);
end
finalize();

    function finalize()
        % Compare the original point, its slack repair, and the best SQP
        % candidate using the refined bound; always retain a feasible input
        % when refinement fails to improve either the merit or certificate.
        current = x;
        x = start;
        bestRef = trace(1,2:5);
        trials = {minimalSlack,current};
        for q = 1:numel(trials)
            v = trials{q};
            if isequal(v,x), continue; end
            [rr,gg,eg,bd] = refined_certificate(M,v);
            if gg <= G0+meritTol && (rr < bestRef(1) || (rr == bestRef(1) && gg < bestRef(2)))
                x = v;
                bestRef = [rr gg eg bd];
            end
        end
        trace(end+1,:) = [iterations bestRef];
        if bestRef(1) <= tol
            status = "certified_" + status;
        elseif isequal(x,start)
            status = "baseline_retained_" + status;
        end
    end

    function [h,B] = values(u)
        magnitudes = reshape(u(1:nActive),[],1);
        % A tangent extension below the numerical bound supplies finite
        % derivatives if the optimizer samples outside its box.
        safe = max(magnitudes,floorMag);
        penalty = sum(sqrt(safe)+(magnitudes-safe)./(2*sqrt(safe)));
        h = -M.r;
        B = zeros(numel(u),3);
        h(1) = h(1)+penalty/M.scale(1);
        if nActive>0
            B(1:nActive,1) = 1./(2*M.scale(1)*sqrt(safe));
        end
        scores = design*u;
        if M.spam
            residual = max(0,1-M.y.*scores);
        else
            residual = scores-M.y;
        end
        for j = 1:2
            ids = M.g==j;
            den = sum(ids)*M.scale(j+1);
            v = residual(ids);
            if M.spam
                h(j+1) = h(j+1)+(v'*v)/den;
                B(:,j+1) = -2*design(ids,:)'*(M.y(ids).*v)/den;
            else
                h(j+1) = h(j+1)+(v'*v)/(2*den);
                B(:,j+1) = design(ids,:)'*v/den;
            end
        end
    end

    function [f,grad] = objective(z)
        [h,B] = values(z(1:end-1));
        f = z(end)+M.k*sum(h);
        grad = [M.k*sum(B,2);1];
    end

    function [c,ceq,grad,eqgrad] = constraints(z)
        [h,B] = values(z(1:end-1));
        c = h-z(end);
        grad = [B;-ones(1,3)];
        ceq = []; eqgrad = [];
    end

    function stop = monitor(z,info,state)
        if strcmp(state,'iter')
            iterations = info.iteration;
            consider(z(1:end-1));
        end
        stop = bestR <= tol;
    end

    function consider(u)
        if any(~isfinite(u)) || any(reshape(u(1:nActive),[],1) < floorMag)
            return
        end
        candidate = zeros(size(x));
        candidate(keep) = signs.*u;
        if M.spam
            candidate(p+2:end) = max(0,1-M.y.*(M.D*candidate(1:d)));
        end
        if max([0;M.A*candidate-M.b]) > 1e-8
            return
        end
        [R,G] = evaluate(M,candidate);
        if G <= G0+meritTol && (R < bestR || (R == bestR && G < bestG))
            x = candidate;
            bestR = R; bestG = G;
        end
    end
end
