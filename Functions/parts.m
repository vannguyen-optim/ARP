function [h,B]=parts(M,x)
% Values and smooth gradients of normalized components (without the penalty).
n=numel(x); p=M.p; h=-M.r; B=sparse(n,3);
for j=1:2
    ids=M.g==j; N=sum(ids); s=M.scale(j+1);
    if M.spam
        rows=p+1+find(ids); v=x(rows);
        h(j+1)=h(j+1)+sum(v.^2)/(N*s);
        B(rows,j+1)=2*v/(N*s);
    else
        D=M.D(ids,:); v=D*x-M.y(ids);
        h(j+1)=h(j+1)+sum(v.^2)/(2*N*s);
        B(:,j+1)=D'*v/(N*s);
    end
end
end
